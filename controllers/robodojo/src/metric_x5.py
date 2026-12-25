"""Use measured camera depth when available, and the native RGB estimator otherwise.
No simulator internals, privileged object poses or stored benchmark observations.
"""
from dataclasses import replace
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from pyrualean.robodojo import RobodojoRobot
from pyrualean.hosts import robodojo_kinematics as kin

class CalibratedX5(RobodojoOfficialColourRobot):
    def camera_meta(self,camera='cam_head',*,step=-1):
        packet=RobodojoRobot.camera_meta(self,camera,step=step)
        if packet.get('intrinsic_matrix') is not None and packet.get('extrinsic_matrix') is not None:
            return packet
        return super().camera_meta(camera,step=step)

    def back_project(self,row,col,camera='cam_head'):
        point=super().back_project(row,col,camera)
        # Retain the colour SDK surface field for programs expecting SeenPoint.
        # Use the same table margin as object_geometry; never invent a second view.
        if self.camera_meta(camera).get('has_depth'):
            return replace(point,surface='object' if point.xyz[2]>kin.TABLE_Z+0.004 else 'table')
        return point
