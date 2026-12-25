"""Select the renderer's physical device without changing physics, controller, or sensors."""
from pathlib import Path
import hashlib
if not __debug__:raise RuntimeError('assertions required')
GPU=PCI=None  # entry.py sets both from AIRDIVE_DEVICE and RT400_PCI
def pci(s):
    parts=s.strip().lower().removeprefix('pci:').replace('.',':').split(':')
    if len(parts)==3:parts=['0000']+parts
    assert len(parts)==4
    return tuple(int(x,16)for x in parts)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bind():
    import sapien
    from sapien.wrapper import scene,engine
    assert digest(Path(scene.__file__))=='9b318264e83475534d56701191ae055b366d4245b2e4e535e90b3e1ffaa01e46'
    assert digest(Path(engine.__file__))=='16acbd34e2fb2f2e03c6df77ef1a7211a0765c037b4fa7a6e8c36975ca19a813'
    assert engine.Scene is scene.Scene is sapien.Scene
    original=scene.Scene.__init__
    def init(self,systems=None):
        if systems is not None:
            for v in systems:
                if isinstance(v,sapien.render.RenderSystem):assert pci(v.device.pci_string)==pci(PCI)
            return original(self,systems)
        dev=sapien.Device('cuda:0')
        assert dev.is_cuda()and dev.can_render() and dev.cuda_id==0 and pci(dev.pci_string)==pci(PCI)
        physics=sapien.physx.PhysxCpuSystem()
        renderer=sapien.render.RenderSystem(dev)
        assert pci(renderer.device.pci_string)==pci(PCI)
        print('AirDive Renderer',renderer.device.pci_string,GPU,flush=True)
        original(self,[physics,renderer])
    scene.Scene.__init__=init
