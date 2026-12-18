"""USD-002. Use real MuJoCo for filtering and the actual USD interpreters for build tests."""
import json
import shutil
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from physics import omx, usd_block as usd
from sdk.manipulator import Manipulator
from tools import asset_pipeline as cli
from verify_grasp import case


def test_actual_pair_bypasses_both_masks():
    template = """<mujoco><worldbody>
      <geom name="floor" type="plane" size="1 1 .1" contype="0" conaffinity="0"/>
      <body pos="0 0 .09"><freejoint/>
        <geom name="ball" size=".1" contype="0" conaffinity="0"/>
      </body></worldbody><contact>{}</contact></mujoco>"""
    def count(pair):
        m=mj.MjModel.from_xml_string(template.format(pair))
        d=mj.MjData(m)
        mj.mj_forward(m,d)
        return d.ncon
    assert count("")==0
    assert count('<pair geom1="ball" geom2="floor"/>')==1


def before_pairs():
    cfg=omx.scene()
    root=ET.fromstring(omx.assemble(cfg))
    contact=root.find("contact")
    for pair in contact.findall("pair"):
        contact.remove(pair)
    return cfg,root


@pytest.mark.parametrize("fault",["mask","excluded","duplicate","role","priority","unknown"])
def test_forbidden_combinations(fault):
    cfg,root=before_pairs()
    pad=root.find(".//geom[@name='link6_0']")
    if fault=="mask":
        pad.attrib.update(contype="0",conaffinity="0")
    if fault=="excluded":
        ET.SubElement(root.find("contact"),"exclude",body1="block",body2="link6")
    if fault=="duplicate":
        ET.SubElement(root.find("contact"),"pair",geom1="link6_0",geom2="block")
    if fault=="role":
        cfg["contact_policy"]["roles"]["WorkSurface"]="deck_0"
    if fault=="priority":
        pad.set("priority","3")
    if fault=="unknown":
        cfg["contact_policy"]["interfaces"]["GripperPad"]={}
    with pytest.raises(ValueError):
        usd.contact_pairs(root,cfg)


def test_either_direction_allows_contact():
    cfg,root=before_pairs()
    pad=root.find(".//geom[@name='link6_0']")
    pad.attrib.update(contype="0",conaffinity="1")
    rows=usd.contact_pairs(root,cfg)
    assert len(rows)==7
    assert {r["geoms"][1] for r in rows}=={"target_12","link6_0","link6_1","link6_2",
                                            "link7_0","link7_1","link7_2"}


def test_combine_and_provenance():
    cfg=case("mu0.08")
    pad=cfg["contact_policy"]["interfaces"]["GripperPad"]
    pad["verified"]=dict(source="table fixture",friction=[.3,.002,.001])
    pad["measured"]=dict(source="measured fixture",friction=[.4,.001,.002])
    r=Manipulator(cfg)
    rows=r.cfg["contact_pairs"]
    assert {p["rule"] for p in rows}=={"override","measured"}
    assert rows[0]["roles"]==["Prop","WorkSurface"]
    assert rows[0]["friction"]==[.08,.08,1e-5,1e-5,1e-5]
    assert rows[-1]["provenance"]=="measured fixture"
    np.testing.assert_equal(r.model.pair_friction[r.model.pair_geom2==r.model.geom("link7_2").id][0],
                            [.4,.4,.001,.002,.002])
    del pad["measured"]
    cfg["objects"][-1]["friction"]=cfg["usd_block"]["default_friction"].copy()
    assert Manipulator(cfg).cfg["contact_pairs"][-1]["rule"]=="verified"
    pad["override"]=dict(source="calibration test",friction=[.2,.001,.002])
    assert Manipulator(cfg).cfg["contact_pairs"][-1]["rule"]=="override"


def test_si_and_float32_roundtrip():
    doc=usd.load()
    obj=omx.scene()["objects"][-1]
    assert obj["mass_kg"]==.025 and obj["size_m"]==[.032,.032,.040]
    assert obj["friction"]==[.8,.0005,.00005] and obj["color"]=="ffc233"
    assert doc["fp32"]["mass"]!=obj["mass_kg"]
    assert np.float32(obj["mass_kg"]).tobytes()==np.float32(doc["fp32"]["mass"]).tobytes()
    assert cli.decimal32(float(np.float32(.12345678)))!=.123
    assert not any(Manipulator().model.geom_priority)


def test_corrupt_and_stale(tmp_path):
    doc=json.loads(usd.PRODUCT.read_bytes())
    doc["prop"]["mass_kg"]=1
    product=tmp_path/"block.json"
    product.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        usd.load(product)
    source=shutil.copytree(usd.SOURCE,tmp_path/"block")
    (source/"block.usda").write_bytes(b"#usda 1.0")
    with pytest.raises(ValueError):
        usd.load(source=source)


def test_optional_failure_is_fatal(tmp_path):
    row=dict(profile_id=usd.PROFILE,profile_version=usd.VERSION,simready_validate_version="2026.10.0",
             tier_versions={"tier_core":"2026.10.0"},
             features_summary={key:dict(blocking_failure=False,passed=False) for key in usd.CAPABILITIES})
    p=tmp_path/"report.json"
    p.write_text(json.dumps({"fixture":row}))
    with pytest.raises(ValueError,match="required by WorldLab"):
        cli.check_report(p)


@pytest.mark.skipif(not (omx.ROOT/".tools/usd-author/Scripts/python.exe").exists(),
                    reason="offline authoring environment required")
@pytest.mark.parametrize("fault",["scale","priority","missing_mass","inertia"])
def test_real_build_rejects_and_preserves_output(tmp_path,fault):
    source=shutil.copytree(usd.SOURCE,tmp_path/"block")
    p=source/"block.usda"
    if fault=="priority":
        p=source/"runnables/physics/mujoco.usda"
        before,after="uniform int mjc:group = 0","uniform int mjc:group = 0\\n        uniform int mjc:priority = 1"
    elif fault=="scale":
        before,after="point3f physics:centerOfMass", 'double3 xformOp:scale = (1, 2, 1)\\n    uniform token[] xformOpOrder = ["xformOp:scale"]\\n    point3f physics:centerOfMass'
    elif fault=="missing_mass":
        before,after="float physics:mass = 0.025",""
    else:
        before,after="0.0000054666666","0.000006"
    text=p.read_text()
    assert before in text
    p.write_text(text.replace(before,after.replace("\\n","\n")))
    product=tmp_path/"published.json"
    product.write_bytes(usd.PRODUCT.read_bytes())
    with pytest.raises((ValueError,RuntimeError),match="unsupported or missing|inertia disagrees|blocking.*|simready.log"):
        cli.build(source,product,tmp_path/"evidence")
    assert product.read_bytes()==usd.PRODUCT.read_bytes()


def test_l4_distinguishes_hash_drift_and_cross_format_drift():
    from copy import deepcopy
    from tools.usd.verify import compare
    old=json.loads((omx.ROOT/"tests/fixtures/p1b_reference.json").read_bytes())["cases"]
    rows={k:dict(v,motion_sha256="a",mjcf_sha256="b",trajectory_sha256="c",
                 ticks=8000,peak_depth_mm=.25,hold_depth_mm=.1) for k,v in old.items()}
    key="mass0.4"
    rows[key]["peak_lift_mm"]+=.49
    assert compare(rows,rows,old)[key]["passed"]
    other=deepcopy(rows)
    other[key]["motion_sha256"]="d"
    assert not compare(rows,other,old)[key]["passed"]
    rows[key]["peak_lift_mm"]+=.02
    assert not compare(rows,rows,old)[key]["passed"]
    rows[key]["peak_lift_mm"]=old[key]["peak_lift_mm"]
    rows[key]["failed"]=["settle"]
    assert not compare(rows,rows,old)[key]["passed"]


@pytest.mark.parametrize("name,expected",[("Newton_1",.8),("mu0.08",.08)])
def test_actual_contact_parameters(name,expected):
    from sdk.manipulator import trajectory
    r=Manipulator(case(name))
    observed=set()
    for phase,q,g in trajectory(r):
        r.command(q,g)
        r.advance()
        for c in r.data.contact:
            names=[r.model.geom(i).name for i in c.geom]
            if "block" not in names:
                continue
            other=next(n for n in names if n!="block")
            if other not in observed:
                assert c.dim==6
                np.testing.assert_array_equal(c.friction[:2],[expected,expected])
                np.testing.assert_array_equal(c.solref,[.006,1])
                np.testing.assert_array_equal(c.solimp,[.95,.99,.001,.5,2])
                observed.add(other)
        if phase=="hold":
            break
    assert {"target_12","link6_2","link7_2"} <= observed


@pytest.mark.skipif(not (omx.ROOT/".tools/usd-author/Scripts/python.exe").exists(),
                    reason="offline authoring environment required")
def test_mass_edit_flows_from_usd_to_compiled_body(tmp_path):
    source=shutil.copytree(usd.SOURCE,tmp_path/"block")
    path=source/"block.usda"
    s=path.read_text().replace("mass = 0.025","mass = 0.05")
    for v in ("0.0000054666666","0.0000042666666"):
        s=s.replace(v,str(float(v)*2))
    path.write_text(s)
    dest=tmp_path/"compiled.json"
    cli.build(source,dest,tmp_path/"build")
    r=Manipulator(omx.scene(dest,source))
    assert r.model.body("block").mass[0]==.05
    assert r.obj["mass_kg"]==.05
    assert r.model.npair==7
