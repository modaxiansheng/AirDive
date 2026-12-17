"""Read the same calibrated RGB-D policy inputs as the other paced trials."""
from pathlib import Path
from unittest.mock import patch
import os,sys,json,hashlib
from functools import partial
from libero_compat import install
install()
from airdive.adapters import libero
from airdive_v2.planner import Planner
from airdive_v3 import evaluate
from scripts import libero_overlap as ov, audit_rim
from airdive_transfer import evaluate as transfer
from scripts import steady_eval
root=Path(__file__).resolve().parent
reset=libero.Libero.reset
def instrument(self):
    obs=reset(self)
    from OpenGL import GL
    ren=GL.glGetString(GL.GL_RENDERER).decode()
    assert 'llvmpipe' in ren.lower(),ren
    return obs
def mesa():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    assert os.environ["MUJOCO_GL"]=="egl" and os.environ["MUJOCO_EGL_DEVICE_ID"]=="0"
def run():
    dispatch=sys.argv.pop(1)
    assert dispatch in ('overlap','wait')
    assert '--paced' in sys.argv and '--mesa' in sys.argv
    registry="transfer"
    routine=partial(ov.episode,registry=registry,dispatch=dispatch)
    with patch.object(libero.Libero,"reset",instrument),patch.object(audit_rim,"software_renderer",mesa),patch.multiple(evaluate,episode=routine,Planner=Planner),transfer.transfer_skills():
        fp=evaluate.fingerprint
        def signature():
            base=ov.fingerprint(fp,registry,dispatch)
            return hashlib.sha256(bytes.fromhex(base)+Path(__file__).read_bytes()+(root/'sim/libero_compat.py').read_bytes()).hexdigest()
        with patch.object(evaluate,'fingerprint',signature):
            evaluate.main()
if __name__=='__main__':run()

