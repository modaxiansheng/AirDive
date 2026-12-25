"""Verify that RGB and depth were written by the real native left camera."""
import gc,time,hashlib
import numpy as np
def bind():
    # A renderer created while building a previous scene owns IDs that
    # may overlap those in the active context. Keep cyclic garbage alive
    # for the duration of this single-reset process, including reset.
    gc.collect()
    gc.disable()
def check(env,label):
    from OpenGL import GL as gl
    from airdive_casa import adapter
    sim=env.native.sim
    ctx=sim._render_context_offscreen
    ctx.gl_ctx.make_current()
    start=time.perf_counter()
    error=gl.glGetError()
    c=ctx.con
    frame=dict(label=label,prior_error=int(error),active=bool(gl.glIsFramebuffer(c.offFBO)),
               resolve=bool(gl.glIsFramebuffer(c.offFBO_r)),ticks=env.steps)
    live=int(gl.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING))
    frame['bound']=live==int(c.offFBO)
    if not all(frame[x]for x in ['active','resolve','bound']):
        frame['valid']=False;return frame
    src=env.raw
    a=src[adapter.IMAGE];b=src[adapter.IMAGE+'_depth'].reshape(256,256)
    def digest(v):return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
    Q=sim.data.qpos.copy();V=sim.data.qvel.copy();t=sim.data.time
    frame.update(rgb_sha=digest(a),depth_sha=digest(b),z_quant=np.nanpercentile(b,[0,50,100]).tolist())
    # Re-read one fixed camera without changing the simulation. Used for
    # auditing only; do not substitute the re-rendered image for the raw one.
    x,y=sim.render(width=256,height=256,camera_name=adapter.VIEW,depth=True)
    frame['after_error']=int(gl.glGetError())
    y=y.reshape(256,256)
    assert np.array_equal(Q,sim.data.qpos)and np.array_equal(V,sim.data.qvel)and t==sim.data.time
    frame['same_rgb']=bool(np.array_equal(a,x[::-1]))
    frame['same_depth']=bool(np.array_equal(b,y[::-1]))
    frame['unflipped']=[bool(np.array_equal(a,x)),bool(np.array_equal(b,y))]
    frame['cam_ms']=(time.perf_counter()-start)*1000
    frame['valid']=bool(frame['same_rgb']and frame['same_depth']and np.isfinite(b).all()and b.max()<=1 and b.min()>=0)
    return frame
