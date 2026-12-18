"""Simulation-only Panda position control and force-limited inbound transport."""
import mujoco as mj
import numpy as np
from fixture import SPEED


def solve(model, data, target):
    # Same hand orientation and gravity compensation as static_motion.hpp.
    work = mj.MjData(model)
    work.qpos[:] = data.qpos
    q = work.qpos[:7]
    rot = np.array([[0,1,0],[1,0,0],[0,0,-1.]])
    limits = model.actuator_ctrlrange[:7]
    jac = np.empty((6,model.nv))
    hand = work.body('hand')
    for _ in range(400):
        mj.mj_forward(model,work)
        current = hand.xmat.reshape(3,3)
        delta = target-hand.xpos
        if np.linalg.norm(delta)<1e-6 and np.linalg.norm(rot-current)<1e-5:
            command = q+work.qfrc_bias[:7]/model.actuator_gainprm[:7,0]
            if np.all((command>=limits[:,0]) & (command<=limits[:,1])):
                return command
            break
        error = np.r_[delta, .5*np.cross(current.T,rot.T).sum(0)]
        mj.mj_jacBody(model,work,jac[:3],jac[3:],hand.id)
        j = jac[:,:7]
        change = j.T @ np.linalg.solve(j@j.T + .0001*np.eye(6), error)
        q[:] = np.clip(q+change/max(1,np.linalg.norm(change)*10),limits[:,0]+.02,limits[:,1]-.02)
    raise ValueError(f'Unreachable hand target {target}')


def contacts(model, data):
    force = np.zeros(6)
    forces = {}
    for i,c in enumerate(data.contact):
        if c.efc_address<0:
            continue
        a,b = c.geom
        if model.geom_bodyid[b] != model.body('tray').id:
            a,b = b,a
        if model.geom_bodyid[b] != model.body('tray').id:
            continue
        mj.mj_contactForce(model,data,i,force)
        name = model.geom(a).name if model.geom(b).name=='tray_base' else None
        if model.geom(b).name=='handle_bar':
            name = model.body(model.geom_bodyid[a]).name
        forces[name] = forces.get(name,0.)+float(force[0])
    return forces


class World:
    def __init__(self, path, display=None):
        self.m = mj.MjModel.from_xml_path(str(path))
        self.d = mj.MjData(self.m)
        mj.mj_resetDataKeyframe(self.m,self.d,self.m.key('home').id)
        mj.mj_forward(self.m,self.d)
        self.integral = 0.
        self.free = 0.
        self.display = display
        self.trace = []

    def step(self):
        # Mirror conveyor_transport.hpp. Only the simulator and evaluator see tray state.
        m,d = self.m,self.d
        tray = d.body('tray')
        x,y,z = tray.xpos
        vx = d.joint('tray_free_joint').qvel[0]
        forces = contacts(m,d)
        force = 0.
        if .42<=x<=.88 and abs(y)<=.16 and abs(z-.306)<.002 and forces.get('support_surface',0)>.5:
            self.free = 0.
            error = SPEED-vx
            candidate = np.clip(self.integral+400*error*m.opt.timestep,-8.,8.)
            raw = 100*error+candidate
            force = np.clip(raw,-8.,8.)
            if force==raw or raw*error<=0:
                self.integral = candidate
        else:
            self.free += m.opt.timestep
            if self.free>.05 or not (.42<=x<=.88 and abs(y)<=.16):
                self.integral = 0.
        tray.xfrc_applied[0] = force
        tray.xfrc_applied[4] = (.30-tray.xipos[2])*force
        if round(d.time/m.opt.timestep)%10==0:
            self.trace.append([d.time,x,y,z,vx,force,forces.get('left_finger',0),forces.get('right_finger',0)])
            if self.display:
                self.display()
        mj.mj_step(m,d)
        if np.any(d.warning.number):
            raise RuntimeError('MuJoCo warning')

    def move(self, seconds, target=None, grip=None):
        start = self.d.ctrl.copy()
        goal = start.copy()
        if target is not None:
            goal[:7] = solve(self.m,self.d,np.array(target))
        if grip is not None:
            goal[7] = grip
        count = round(seconds/self.m.opt.timestep)
        for i in range(1,count+1):
            u = i/count
            self.d.ctrl[:] = start+(goal-start)*u*u*(3-2*u)
            self.step()
