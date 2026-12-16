"""A user detector with the WorldLab interface. No changes in core are required."""
from experiments.detectors import Color


class BlueDetector(Color):
    """Reuse the component algorithm with the blue HSV intervals from the config."""
    def __init__(self,path,device,size):
        super().__init__(path,device,size)
        self.names={0:"blue region"}
        self.metadata["id"]="custom-blue"
