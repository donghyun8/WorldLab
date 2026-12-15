"""WorldLab original procedural set. Local coordinates are right/up/back (glTF), metres."""
import json
from pathlib import Path
import struct
from math import pi, cos, sin
import hashlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'godot/models'
OUT.mkdir(exist_ok=True)
atlas = Image.new('RGB',(1024,1024),'white')
draw = ImageDraw.Draw(atlas)
labels = {}
catalog = {}
items = []
rng = np.random.default_rng(819)
steel='304353'
rim='526876'
teal='267681'
dark='183447'
mint='53b6af'
black='162331'
paper='f6eedb'
white='fff9e9'
orange='f67429'
amber='ffb335'
red='cb4930'
wood='d89c62'
wall='e7d8c4'
X,Y,Z=np.eye(3)
I=np.eye(3)

def unit(v):
    return v/np.linalg.norm(v)

def rot(axis,a):
    x,y,z=axis=unit(np.array(axis))
    return cos(a)*I+(1-cos(a))*np.outer(axis,axis)+sin(a)*np.array([[0,-z,y],[z,0,-x],[-y,x,0]])

def linear(c):
    a=np.array(list(bytes.fromhex(c)))/255
    return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)

def vec(v):
    return np.asarray(v,dtype=float)

def frame(axis):
    n=unit(axis)
    x=unit(np.cross(Y if abs(n[1])<.99 else Z,n))
    return np.column_stack((x,np.cross(n,x),n))

class Part:
    def __init__(self):
        self.p=[]
        self.n=[]
        self.c=[]
        self.uv=[]
        self.f=[]

    def add(self,p,n,c,f,t=1,uv=None):
        self.f.extend(np.asarray(f)+len(self.p))
        self.p.extend(p)
        self.n.extend(n)
        self.c.extend(np.broadcast_to(linear(c),(len(p),3)))
        self.uv.extend(uv if uv is not None else [(-t,0)]*len(p))

    def box(self,p,s,c,r=0,t=1,R=I):
        h=vec(s)*.5
        r=min(r,h.min()*.9)
        for j in range(3):
            for side in (-1,1):
                u,v=(j+1)%3,(j+2)%3
                m=4 if r else 2
                a,b=np.indices((m,m)).reshape(2,-1)
                block=np.zeros((m*m,3))
                block[:,j]=h[j]*side
                for k,w,d in ((u,a,1),(v,b,side)):
                    dims=[-h[k],r-h[k],h[k]-r,h[k]] if r else [-h[k],h[k]]
                    block[:,k]=np.array(dims)[w]*d
                if r:
                    inner=np.clip(block,r-h,h-r)
                    normals=block-inner
                    normals/=np.linalg.norm(normals,axis=-1,keepdims=True)
                    block=inner+r*normals
                else:
                    normals=np.tile(I[j]*side,(4,1))
                base=np.arange(m*m).reshape(m,m)[:-1,:-1].reshape(-1,1,1)
                f=(base+[[0,m,m+1],[0,m+1,1]]).reshape(-1,3)
                self.add(block@R.T+p,normals@R.T,c,f,t)

    def tube(self,a,b,r,c,t=1,N=16,r2=None):
        # Closed tapered surface. Basis and cap winding point outwards.
        a,b=vec(a),vec(b)
        rr=r if r2 is None else r2
        d=b-a
        ax=unit(d)
        F=frame(d)
        angles=np.arange(N)*2*pi/N
        q=np.stack((np.cos(angles),np.sin(angles)),1)@F[:,:2].T
        p=np.vstack((a+q*r,b+q*rr))
        n=q+(r-rr)/np.linalg.norm(d)*ax
        n/=np.linalg.norm(n,axis=1,keepdims=True)
        i=np.arange(N)
        j=(i+1)%N
        self.add(p,np.vstack((n,n)),c,np.vstack((np.c_[i,j,j+N],np.c_[i,j+N,i+N])),t)
        self.add(np.vstack((p,a,b)),np.vstack((np.tile(-ax,(N,1)),np.tile(ax,(N,1)),-ax,ax)),c,
                 np.vstack((np.c_[i*0+2*N,j,i],np.c_[i*0+2*N+1,i+N,j+N])),t)

    def rod(self,a,b,w,c,d=None,r=.008,t=1):
        a,b=vec(a),vec(b)
        self.box((a+b)/2,[w,d or w,np.linalg.norm(b-a)],c,r,t,frame(b-a))

    def tag(self,text,p,w,h,bg=white,fg=dark,R=I):
        k=text,bg,fg
        if k not in labels:
            idx=len(labels)
            assert idx<64
            x,y=idx%4*256,idx//4*64
            draw.rectangle((x,y,x+255,y+63),fill='#'+bg)
            font=ImageFont.truetype("arialbd.ttf",min(51,400//len(text)))
            draw.text((x+128,y+30),text,font=font,anchor='mm',fill='#'+fg)
            labels[k]=[(x+3,y+61),(x+253,y+61),(x+253,y+3),(x+3,y+3)]
        quad=np.array([[-w,-h,0],[w,-h,0],[w,h,0],[-w,h,0]])*.5
        self.add(quad@R.T+p,[R[:,2]]*4,'ffffff',[[0,1,2],[0,2,3]],uv=vec(labels[k])/1024)

    def save(self,name,semantic,collision=None):
        data=bytearray()
        doc=dict(asset=dict(version="2.0",generator="WorldLab Studio 1"),scene=0,
                 scenes=[dict(nodes=[0])],nodes=[dict(mesh=0,name=name)],
                 meshes=[dict(primitives=[dict(attributes=dict(POSITION=0,NORMAL=1,COLOR_0=2,TEXCOORD_0=3),indices=4)])],
                 accessors=[],bufferViews=[])
        for i,a in enumerate((self.p,self.n,self.c,self.uv,self.f)):
            buf=np.array(a,dtype='<f4' if i<4 else '<u4')
            acc=dict(bufferView=i,componentType=5126 if i<4 else 5125,count=len(buf) if i<4 else buf.size,
                     type=['VEC3','VEC3','VEC3','VEC2','SCALAR'][i])
            if i==0: acc.update(min=buf.min(0).tolist(),max=buf.max(0).tolist())
            doc['accessors'].append(acc)
            doc['bufferViews'].append(dict(buffer=0,byteOffset=len(data),byteLength=buf.nbytes,target=34962 if i<4 else 34963))
            data+=buf.tobytes()
        doc['buffers']=[dict(byteLength=len(data))]
        j=json.dumps(doc,separators=(',',':')).encode()
        j+=b' '*(-len(j)%4)
        glb=struct.pack('<4sIII4s',b'glTF',2,28+len(j)+len(data),len(j),b'JSON')+j+struct.pack('<I4s',len(data),b'BIN\0')+data
        (OUT/(name+'.glb')).write_bytes(glb)
        catalog[name]=dict(version=1,semantic=semantic,source="assets/build.py",glb=name+".glb",
            sha256=hashlib.sha256(glb).hexdigest(),triangles=len(self.f),bounds_m=[np.min(self.p,0).tolist(),np.max(self.p,0).tolist()],
            material='studio.gdshader',texture='labels.png',collision=collision,license='WorldLab original')
        return name

def put(name,p,yaw=0,count=None):
    # Convert glTF axes to WorldLab. Rotation is around world +Z.
    x,y,z=p
    c=catalog[name]['collision']
    obj=dict(id=name+'_'+str(len(items)),asset=name,position_m=[-z,-x,y],
             quat_xyzw=[0,0,sin(yaw/2),cos(yaw/2)],instance_id=count or len(items)+1,
             role='Static Collision' if c else 'Visual Only')
    items.append(obj)
    return obj

def proxy(x,y,z):
    return dict(shape='box',size_m=[z,x,y])

def begin():
    global part,B,T,S,L
    part=Part()
    B,T,S,L=part.box,part.tube,part.rod,part.tag
    return part

# Surfaces: 1 powder coat, 2 wood, 3 floor, 4 plaster, 5 metal, 6 emissive, 7 foliage.
begin()
B([0,0,0],[10,.16,11],'a4aaab',0,3)
for x in [-1.45,.05]:
    B([x,.081,0],[.055,.002,8.5],amber)
for z in [-4.,3.8]:
    B([-.7,.081,z],[1.5,.002,.05],amber)
for z in np.arange(-3.7,3.8,.56):
    B([-1.62,.082,z],[.11,.003,.24],white,0,1,rot(Y,.48))
put(part.save('deck','floor',proxy(10,.16,11)),[0,-.08,0])

begin()
B([0,0,0],[10,4.8,.18],wall,0,4)
B([0,-1.96,.103],[9.98,.87,.04],'91aba7')
B([0,-1.5,.13],[9.98,.055,.035],orange)
B([0,-2.31,.15],[9.98,.18,.09],steel)
put(part.save('partition','wall',proxy(10,4.8,.18)),[0,2.4,-5.4])
put('partition',[0,2.4,5.4],pi)
begin()
B([0,0,0],[10.75,4.8,.18],wall,0,4)
B([0,-1.9,.1],[10.75,1,.08],teal)
put(part.save('side','wall',proxy(10.75,4.8,.18)),[4.94,2.4,0],-pi/2)
begin()
B([0,4.78,0],[10,.13,11],'9a7655',0,2)
for z in [-5,-2.5,0,2.5,5]:
    B([0,4.52,z],[10,.32,.14],steel)
    B([0,4.36,z],[10,.035,.28],rim)
    for x in [-4.83,4.77]:
        B([x,2.33,z],[.19,4.66,.21],steel,.012)
        S([x,3.45,z],[x*.78,4.5,z],.13,rim)
        B([x,.23,z],[.26,.46,.28],orange,.01)
for x in np.arange(-4.5,4.6,.65): B([x,4.67,0],[.06,.1,10.8],wood)
for x in [3.8,4.21,-3.9]:
    T([x,4.12,-5.3],[x,4.12,5.3],.115,'839697',5)
    for z in range(-5,6): T([x,4.12,z],[x,4.12,z+.045],.13,steel)
for x in [-2.4,1.5]:
    for z in [-3.8,-1.1,1.9,4.3]:
        for dx in [-.65,.65]: T([x+dx,3.69,z],[x+dx,4.68,z],.01,black,N=6)
        B([x,3.66,z],[1.65,.092,.24],steel,.02)
        B([x,3.60,z],[1.57,.042,.207],'fff2c7',.015,6)
put(part.save('gantry','structure'),[0,0,0])

begin()
for y,h in [(.39,.78),(4.43,.78)]: B([0,y,0],[.22,h,10.7],wall,0,4)
for y in [.77,4.05]: B([.08,y,0],[.43,.12,10.65],wood,.01,2)
for z in [-5,-2.5,0,2.5,5]:
    for dz in [-.99,-.5,0,.5,.99]:
        B([0,2.4,z+dz],[.13,3.3,.052],steel,.006)
for y in [.89,2.38,3.5,4.02]: B([0,y,0],[.16,.058,10.75],steel,.005)
put(part.save('windows','clerestory'),[-4.95,0,0])
begin()
B([0,-.15,0],[18,.2,39],'87a771',0,7)
# Campus perimeter, stepped silhouettes, shrub clusters between the windows.
for j in range(15):
    z=(j-7)*2.34
    h=rng.uniform(2.9,5.4)
    B([-7,h*.5,z],[2.,h,2.315],rng.choice(['91b8c1','80a6af','a4c8cd']))
    B([-5.975,h-.15,z],[.06,.125,2.33],paper)
    for y in np.arange(1.25,h-.58,1.22):
        B([-5.972,y,z],[.074,.725,1.91],'618c9d')
        for k in (-1,0,1): B([-5.92,y,z+k*.482],[.05,.746,.032],white)
    for x in [-3.7,.05,2.62]:
        for k in range(4):
            a=vec([x+rng.uniform(-.46,.46),.05,z+k*.58])
            T(a,a+Y*rng.uniform(.55,1.38),.56,rng.choice(['618d49','96af4a','7e9943']),7,7,.344)
for z in np.arange(-10,11,1.5):
    B([1.25,0,z],[1.68,.029,1.48],'c4ba9f')
    B([1.76,.535,z],[.055,.062,1.5],paper)
    B([1.76,.255,z],[.071,.546,.074],steel)
for _ in range(15):
    x,z=rng.uniform(-3,2),rng.uniform(-11,11)
    T([x,0,z],[x,3,z],.11,'775a44',r2=.065)
    for k in range(7):
        p=np.array([x,rng.uniform(1.8,3.2),z])+rng.uniform(-.75,.75,3)
        T(p-Y*.85,p+Y*.35,.25,rng.choice(['679553','98bd58','a9bd54']),7,8,1.02)
        T(p+Y*.35,p+Y*1.3,1.02,'bfcd64',7,8,.28)
put(part.save('courtyard','exterior'),[-9.7,0,0])

# Identity wall and sliding door
begin()
L('WorldLab',[.36,0,.024],2.9,.70,wall,dark)
p=np.array([-1.42,0,.035])
hexagon=[p+.394*vec([sin(i*pi/3),cos(i*pi/3),0]) for i in range(6)]
for i,v in enumerate(hexagon):
    S(hexagon[i-1],v,.052,orange,r=.006)
    if i%2: S(p,v,.052,orange,r=.006)
put(part.save('wordmark','sign'),[0,3.39,-5.305])
begin()
B([0,1.3,.08],[2.7,2.6,.12],black)
for i in (-1,1):
    x=i*.65
    B([x,1.27,.16],[1.265,2.54,.11],'366774',.023)
    for k in range(7): B([x+(k-3)*.167,1.3,.223],[.014,2.35,.02],dark)
    for h in [.1,1.24,2.45]: B([x,h,.24],[1.23,.07,.065],rim,.012)
    S([x-.55,.13,.24],[x+.55,1.23,.24],.065,rim)
    B([i*.16,1.07,.28],[.05,.31,.09],black,.01)
    B([x,1.77,.23],[.81,.54,.055],steel,.012)
    B([x,1.77,.265],[.746,.47,.025],'487885')
B([0,2.66,.27],[3.35,.11,.1],steel,.012)
L('BAY  01',[0,2.68,.324],.65,.16,orange,white)
put(part.save('bay','door'),[0,0,-5.3])
begin()
B([0,0,0],[2.65,.105,1.24],wood,.022,2)
B([0,-.13,0],[2.43,.16,1.1],teal,.018)
for x in (-1.13,1.13):
    for z in (-.455,.455):
        B([x,-.485,z],[.118,.77,.115],teal,.015)
        B([x,-.845,z],[.14,.09,.14],black,.01)
    B([x,-.68,0],[.09,.09,1.01],dark,.008)
B([0,-.6,-.46],[2.25,.19,.07],steel,.012)
for x in [-.8,0,.8]:
    B([x,-.137,.557],[.76,.135,.028],'39838a',.01)
    B([x,-.13,.591],[.23,.024,.053],steel,.008)
L('WL  /  01',[1.036,-.008,.621],.28,.068,orange,white)
# Physical proxy is the load-bearing top only.
put(part.save('bench','workbench',proxy(2.65,.105,1.24)),[1.38,.89,.72])
put('bench',[-2.86,.89,-4.47])
put('bench',[3.96,.89,3.27],-pi/2)

begin()
B([0,0,0],[1.26,.01,.69],'3b7390',.003)
for x in range(-6,7): B([x*.098,.0052,0],[.0014,.0004,.61],'8fc2ce')
for z in range(-3,4): B([0,.0053,z*.098],[1.18,.0004,.0013],'8fc2ce')
for i in [-1,1]:
    B([i*.6,.0056,0],[.004,.0004,.632],paper)
    B([0,.0056,i*.315],[1.2,.0004,.004],paper)
    for j in [-1,1]:
        for k in range(5):
            for l in range(5):
                B([i*.534+.02*(k-2),.006,j*.25+.02*(l-2)],[.02,.001,.02],white if (k+l)%2 else black)
put(part.save('target','calibration_mat',proxy(1.26,.01,.69)),[1.19,.9475,.91])
begin()
B([0,0,0],[.16,.16,.16],amber,.008)
for i in [-1,1]:
    B([0,.03,.0802],[.091,.012,.0004],paper)
    B([.027,-.012,.0802],[.013,.07,.0004],paper)
put(part.save('sample','test_object',proxy(.16,.16,.16)),[1,1.0325,.97],count=65535)
begin()
T([0,-.1,0],[0,.1,0],.074,mint,N=32)
put(part.save('drum','test_object',dict(shape='cylinder',size_m=[.074,.2])),[1.4,1.0525,.825],count=2049)
begin()
B([0,0,0],[.19,.083,.117],red,.009)
put(part.save('brick','test_object',proxy(.19,.083,.117)),[1.561,.994,.992],.35,count=10001)

# Industrial display model only. Tapered links and rubber cable.
begin()
B([0,.037,0],[.44,.074,.42],steel,.02,5)
for i in [-1,1]:
    for j in [-1,1]: T([i*.18,.072,j*.17],[i*.18,.091,j*.17],.019,rim,5,6)
T([0,.065,0],[0,.182,0],.176,orange,1,32,.142)
T([0,.16,0],[0,.195,0],.146,black,5,32)
T([0,.19,0],[0,.32,0],.139,paper,1,32,.108)
joints=vec([[0,.303,0],[-.26,.872,-.12],[-.81,.703,.336],[-.94,.482,.559]])
for i,(a,b) in enumerate(zip(joints,joints[1:])):
    r=.108-i*.018
    S(a,b,2*r,rng.choice([white,paper]),1.76*r,.033)
    S(a+(b-a)*.2+Z*r*.87,b-(b-a)*.2+Z*r*.87,1.23*r,orange,.23*r,.011)
    T(a-Z*r*1.2,a+Z*r*1.2,r*1.14,black,5,32)
    T(a+Z*r*1.19,a+Z*r*1.32,r*.92,rim,5,32)
    T(a+Z*r*1.3,a+Z*r*1.38,r*.55,orange,1,24)
    for k in range(6):
        u=a+vec([.76*r*cos(k*pi/3),.76*r*sin(k*pi/3),1.32*r])
        T(u,u+.005*Z,.007,black,5,6)
a=joints[-1]
T(a,a-.092*Y,.071,steel,5,24)
T(a-.089*Y,a-.115*Y,.073,orange,1,24)
B(a-.143*Y,[.175,.061,.099],white,.013)
for k in (-1,1):
    S(a+X*k*.055-Y*.168,a+X*k*.094-Y*.215,.032,steel,.045)
    S(a+X*k*.094-Y*.215,a+X*k*.094-Y*.282,.032,black,.045)
for a,b in zip(joints,joints[1:]):
    mid=(a+b)/2+Y*.23-Z*.24
    prev=a-Z*.11
    for t in np.linspace(.1,1,10):
        v=(a-Z*.11)*(1-t)**2+2*t*(1-t)*mid+t*t*(b-Z*.11)
        T(prev,v,.019,black,N=8)
        prev=v
put(part.save('arm_mockup','display_robot'),[1.94,.943,.411])

begin()
T([0,0,0],[0,.026,0],.126,black,5,32)
T([0,.02,0],[0,.33,0],.023,rim,5)
B([0,.35,0],[.303,.108,.092],white,.03)
B([0,.35,.046],[.27,.085,.015],black,.006)
for x in [-.087,.087]:
    for z,r,c in [(.05,.035,rim),(.06,.028,black),(.07,.018,'357095')]:
        T([x,.35,z],[x,.35,z+.01],r,c,N=24)
    T([x-.006,.358,.08],[x-.006,.358,.083],.005,white,6,8)
B([0,.351,.056],[.017,.011,.006],mint,0,6)
put(part.save('sensor_head','camera_prop'),[.454,.943,.42],.48)

begin()
B([0,.217,0],[.54,.22,.73],orange,.055)
B([0,.32,0],[.51,.104,.682],paper,.037)
B([0,.16,0],[.49,.17,.78],steel,.03)
for i in [-1,1]:
    for j in [-1,1]:
        p=vec([i*.284,.142,j*.251])
        T(p-X*.06,p+X*.06,.142,black,1,28)
        for k in range(16):
            a=k*pi/8
            B(p+vec([0,.139*cos(a),.139*sin(a)]),[.121,.012,.028],steel,0,1,rot(X,a))
        T(p+i*X*.056,p+i*X*.067,.085,white,5,24)
        T(p+i*X*.067,p+i*X*.072,.052,orange,1,20)
    B([i*.15,.186,.399],[.093,.045,.016],'ffe9b3',.007,6)
L('W L   0 1',[0,.299,.371],.203,.048,dark,white)
put(part.save('cart_mockup','display_vehicle'),[-2.15,0,.29],.58)
put('sensor_head',[-2.15,.374,.29],.58)


begin()
B([0,0,0],[1.18,.83,.618],dark,.026)
B([0,.433,0],[1.225,.052,.68],wood,.012,2)
for x in [-.288,.288]:
    for j in range(4):
        y=.298-.189*j
        B([x,y,.316],[.553,.174,.036],teal if j!=1 else '318088',.012)
        B([x,y+.026,.35],[.22,.026,.038],steel,.008,5)
        B([x-.197,y+.031,.337],[.082,.033,.005],paper)
for x in [-.5,.5]:
    for z in [-.24,.24]:
        T([x-.034,-.444,z],[x+.034,-.444,z],.048,black)
put(part.save('drawers','storage',proxy(1.18,.83,.618)),[-4.41,.492,0],pi/2)
for z in [-3.6,-2.4,-1.2,1.2,2.4,3.6]: put('drawers',[-4.41,.492,z],pi/2)
for x in [2.16,3.37]: put('drawers',[x,.492,-4.75])
begin()
for x in [-1,1]:
    for z in [-1,1]:
        B([x*.91,0,z*.31],[.065,2.62,.069],steel,.01,5)
for i,y in enumerate([-1.13,-.55,.03,.61,1.19]):
    B([0,y,0],[1.96,.063,.74],wood,.008,2)
    B([0,y-.041,.3],[1.93,.058,.084],orange if i==4 else rim,.006)
    if i==4: break
    for k in range(3):
        x=(k-1)*.59
        if i==2 and k==1:
            for j in range(5):
                B([x-.185+j*.093,y+.239,0],[.082,.418,.46],[teal,orange,white,amber,rim][j],.006)
                B([x-.185+j*.093,y+.324,.233],[.055,.094,.011],paper)
            continue
        c=[rim,'355864','ac805a',teal][(i+k)%4]
        B([x,y+.224,0],[.514,.381,.58],c,.02)
        B([x,y+.415,0],[.545,.04,.615],steel if i!=2 else wood,.01)
        B([x,y+.337,.29],[.148,.034,.026],black,.008)
        L(['Motors','Sensors','Tools','Cables','Gears','Misc','Cells','Kits','Vision','Parts','Tape','Spare'][i*3+k],
          [x,y+.211,.293],.292,.085)
put(part.save('rack','storage',proxy(1.96,2.62,.74)),[4.33,1.31,-1],-pi/2)
put('rack',[4.33,1.31,-3.15],-pi/2)
put('rack',[2.82,1.31,4.83],pi)
put('rack',[-2.85,1.31,4.83],pi)

begin()
B([0,0,0],[2.31,1.15,.12],wood,.02,2)
B([0,0,.067],[2.24,1.08,.028],'b87d4c',0,8)
for i in range(9):
    x=(i-4)*.232
    a=.13+rng.uniform(-.17,.17)
    S([x,.33,.112],[x+a*.22,-.061,.112],.034,rim,r=.006,t=5)
    S([x+a*.22,-.061,.112],[x+a*.32,-.316,.112],.065,[red,amber,teal][i%3],r=.015)
    if i%2: B([x,.337,.114],[.18,.089,.078],steel,.014)
    else: T([x,.31,.096],[x,.31,.146],.052,steel,N=8)
L('TOOL   WALL',[0,-.448,.089],.54,.11,steel,paper)
put(part.save('tools','tool_wall'),[4.74,1.93,3.08],-pi/2)
put('tools',[2.847,1.87,-5.206])
begin()
T([0,.02,0],[0,.05,0],.199,steel,5,20)
B([0,.227,0],[.094,.42,.062],rim,.014)
B([0,.392,0],[.94,.546,.066],black,.019)
B([0,.392,.034],[.902,.498,.005],'173452')
for i in range(18):
    h=.07+.185*abs(sin(i*.31))
    B([-.358+i*.042,.23+h*.5,.038],[.028,h,.003],mint if i<13 else orange,0,6)
L('W O R L D  /  01',[-.17,.563,.041],.425,.067,dark,white)
B([0,.017,.342],[.643,.031,.198],steel,.009)
for j in range(4):
    for i in range(14):
        B([-.273+i*.042,.037,.285+j*.038],[.036,.011,.03],rim if i!=13 else orange)
put(part.save('station','terminal'),[-2.74,.943,-4.71])
put('station',[3.94,.943,3.52],-pi/2)

begin()
T([0,.0,0],[0,.27,0],.121,'cb6336',N=24,r2=.172)
T([0,.25,0],[0,.294,0],.181,'e4773f',N=24)
T([0,.29,0],[0,.298,0],.155,'59402c')
for i in range(22):
    angle=i*2.4
    d=vec([sin(angle),0,cos(angle)])
    v=np.cross(Y,d)
    base=Y*.28
    end=base+d*rng.uniform(.14,.48)+Y*rng.uniform(.16,.66)
    mid=(base+end)*.5+Y*.212
    T(base,mid,.008,'44814d',N=5)
    c=rng.choice(['538f49','246c54','7da84d','429162'])
    p=[base+(mid-base)*.56,mid-v*.078,mid+Y*.042,mid+v*.078,end]
    for f in [[0,1,2],[0,2,3],[1,4,2],[2,4,3]]:
        for sign in [-1,1]:
            tri=vec([p[k] for k in f[::sign]])
            n=unit(np.cross(tri[1]-tri[0],tri[2]-tri[0]))
            part.add(tri,[n]*3,c,[[0,1,2]],7)
put(part.save('fern','plant'),[-4.36,.952,1.24])
for pos in [[-4.36,.952,-2.72],[2.19,.952,-4.81],[4.37,2.538,-.63],[-3.62,.943,-4.42],[3.81,.943,2.42],[-3.21,2.538,4.7]]:
    put('fern',pos)
begin()
T([0,0,0],[0,.171,0],.069,white,N=32,r2=.077)
T([0,.171,0],[0,.172,0],.069,'503125',N=32)
for k in range(12):
    def handle(j): return [.066+.063*sin(j*pi/12),.09+.053*cos(j*pi/12),0]
    T(handle(k),handle(k+1),.011,paper,N=8)
L('WL',[0,.095,.078],.074,.034,paper,teal)
put(part.save('mug','mug'),[2.21,.943,1.038])
put('mug',[-2.03,.943,-4.31])
begin()
T([0,.562,0],[0,.627,0],.24,wood,2,32)
for i in range(4):
    d=rot(Y,i*pi/2)@X
    T(.226*d,.54*Y+.135*d,.023,steel,5,10)
T([0,.185,0],[0,.2,0],.196,steel,N=24)
put(part.save('stool','seat'),[2.55,0,1.78])
put('stool',[-2.72,0,-3.53])
# Blueprints, task lights, and a materials staging corner.
begin()
B([0,0,0],[1.04,1.22,.048],steel,.012)
B([0,0,.027],[.976,1.146,.012],'255487')
L('ARM    /   04',[0,.437,.034],.74,.165,'255487',white)
for x in np.arange(-.4,.41,.08): B([x,-.06,.034],[.002,.766,.001],'4b769e')
for y in np.arange(-.45,.31,.08): B([0,y,.034],[.86,.002,.001],'4b769e')
for i in range(3):
    a,b=[vec([*p,.042]) for p in [[.216,-.325],[.27,-.02],[.043,.173],[-.23,.066]][i:i+2]]
    S(a,b,.031,white,.005,r=0)
    T(a,a+Z*.01,.038,white,N=16)
    T(a+Z*.01,a+Z*.011,.022,teal,N=12)
B([.211,-.373,.042],[.244,.04,.008],paper)
B([-.23,.03,.045],[.05,.105,.01],white)
for x in [-.275,-.185]: B([x,-.046,.045],[.016,.095,.012],white)
put(part.save('drawing','poster'),[-2.394,2.12,-5.268])
put('drawing',[4.796,2.15,.82],-pi/2)
begin()
T([0,0,0],[0,.041,0],.13,steel,N=24)
for z in [-.019,.019]:
    S([0,.035,z],[-.124,.398,z],.028,steel,r=.002)
    S([-.124,.398,z],[.084,.603,z],.029,steel,r=.002)
T([-.124,.398,-.044],[-.124,.398,.044],.041,orange,N=16)
T([.083,.613,0],[.228,.512,0],.046,orange,N=24,r2=.115)
T([.228,.512,0],[.233,.508,0],.106,'ffe5b7',6,24)
put(part.save('lamp','task_light'),[-3.27,.943,-4.71])
put('lamp',[3.8,.943,2.91],pi/2)
begin()
B([0,0,0],[.42,.332,.363],'bd8f5b',.011)
B([0,.002,0],[.068,.333,.365],'dfbb80')
L('W L   /   02',[-.079,-.04,.184],.169,.067)
for j in range(8):
    B([.066+j*.012,-.082,.183],[.003+(j%3)*.001,.036,.002],dark)
put(part.save('parcel','packaging',proxy(.42,.332,.363)),[-4.29,1.118,2.338],pi/2)
for j in range(3):
    for h in range(3-j):
        put('parcel',[-.58+j*.46,.166+h*.333,4.96],pi)
for j in range(3):
    put('parcel',[4.32,2.7,-3.72+j*.57],-pi/2)
begin()
for k in range(4):
    B([-.43+k*.261,0,0],[.215,.28,.216],[orange,rim,teal,amber][k],.02)
    B([-.43+k*.261,.155,0],[.223,.035,.232],paper,.006)
    B([-.43+k*.261,-.013,.113],[.139,.088,.01],white)
B([0,-.172,0],[1.39,.067,.362],wood,.006,2)
put(part.save('supplies','materials'),[4.673,1.473,.804],-pi/2)
put('supplies',[-.04,1.685,5.073],pi)
# Dynamic calibration token. No robot actuation.
items.append(dict(id='spinner',shape='box',role='Interactive',mass_kg=.12,omega_local_rad_s=[0,0,1.7],
    size_m=[.112,.165,.115],position_m=[-.75,-.767,1.014],color='267abd',instance_id=256,
    quat_xyzw=[0,0,0,1],semantic='test_object',material=[.39,.05]))
atlas.save(OUT/'labels.png')
(OUT/'catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
scene=dict(scene_revision=1,timestep_ns=2000000,gravity_m_s2=[0,0,0],
           preview=dict(position_m=[-3.77,.16,1.647],target_m=[.78,-.266,1.22]),objects=items)
(ROOT/'scenes/studio.json').write_text(json.dumps(scene,indent=2)+'\n')
print(len(catalog),'assets',len(items),'objects',sum(catalog[o['asset']]['triangles'] for o in items if 'asset' in o),'triangles')

