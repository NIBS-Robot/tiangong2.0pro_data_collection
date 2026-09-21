#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Forward kinematics for two 7-DOF arm chains:
  * Tiangong 2.0 Pro upper body (tg2p, arm-only upper body, base = pelvis)
  * Astrabot XR1 EVT2 (xr1, base = base_link)

Task-specified URDF/ROS joint convention:
    T_parent_child = Translate(xyz) @ Rz(yaw) @ Ry(pitch) @ Rx(roll) @ Rot(axis, theta)
    fixed joints -> theta = 0
Robot frames follow ROS REP-103: +x forward, +y left, +z up.

Joint chains are re-derived by walking parent links upward from *_tcp_link to the
base link (NOT hardcoded from the task JSON).  For tg2p the real_robot.launch.py
rewrite of body_yaw_joint (revolute -> fixed) is applied to the URDF text and
re-parsed, so the numbers below come from the file the real launch actually uses.
"""
import numpy as np, re
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares

TG2P_URDF = '/home/ws/src/tiangong2pro_urdf/urdf/tiangong2.0_pro_urdf.urdf'
XR1_URDF  = '/home/ws/src/astrabot_xr1_evt2_description/urdf/astrabot_xr1_evt2_arm_description.urdf'
REWRITTEN = '/home/nibs/.claude/jobs/77601337/tmp/tg2p_after_launch_rewrite.urdf'
np.set_printoptions(precision=6, suppress=True, linewidth=200)

# ------------------------------------------------------------------ URDF parsing
def rpy_to_R(r, p, y):
    cr, sr = np.cos(r), np.sin(r); cp, sp = np.cos(p), np.sin(p); cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    Ry = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    Rz = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    return Rz @ Ry @ Rx

def parse_urdf(path):
    s = open(path).read()
    joints = {}
    for m in re.finditer(r'<joint\s+name="([^"]+)"\s+type="([^"]+)">(.*?)</joint>', s, re.S):
        name, typ, body = m.group(1), m.group(2), m.group(3)
        xyz = np.zeros(3); rpy = np.zeros(3)
        o = re.search(r'<origin([^/>]*)/?>', body)
        if o:
            a = o.group(1)
            mx = re.search(r'xyz="([^"]+)"', a); mr = re.search(r'rpy="([^"]+)"', a)
            if mx: xyz = np.array([float(v) for v in mx.group(1).split()])
            if mr: rpy = np.array([float(v) for v in mr.group(1).split()])
        ma = re.search(r'<axis\s+xyz="([^"]+)"', body)
        axis = np.array([float(v) for v in ma.group(1).split()]) if ma else np.zeros(3)
        joints[name] = dict(name=name, type=typ,
                            parent=re.search(r'<parent\s+link="([^"]+)"', body).group(1),
                            child =re.search(r'<child\s+link="([^"]+)"', body).group(1),
                            xyz=xyz, rpy=rpy, axis=axis)
    return joints

def apply_launch_rewrite(s):
    """real_robot.launch.py: re.subn on the body_yaw_joint revolute block."""
    pat = re.compile(r'<joint name="body_yaw_joint" type="revolute">.*?</joint>', re.S)
    rep = ('<joint name="body_yaw_joint" type="fixed">\n'
           '      <origin xyz="0 0 0" rpy="0 0 0"/>\n'
           '      <parent link="pelvis"/>\n'
           '      <child link="waist_yaw_link"/>\n    </joint>')
    return pat.subn(rep, s)

def chain_to(joints, base, tip):
    bychild = {j['child']: j for j in joints.values()}
    ch, cur = [], tip
    while cur != base:
        j = bychild[cur]; ch.append(j); cur = j['parent']
    return list(reversed(ch))

def axis_angle_R(axis, th):
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.eye(3)
    a = axis / n
    K = np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]])
    return np.eye(3) + np.sin(th)*K + (1-np.cos(th))*(K@K)

def fk(ch, q):
    T = np.eye(4)
    for j in ch:
        th = 0.0 if j['type'] == 'fixed' else q.get(j['name'], 0.0)
        A = np.eye(4); A[:3,:3] = rpy_to_R(*j['rpy']); A[:3,3] = j['xyz']
        B = np.eye(4); B[:3,:3] = axis_angle_R(j['axis'], th)
        T = T @ A @ B
    return T

def rev_names(ch):
    return [j['name'] for j in ch if j['type'] != 'fixed']

# ------------------------------------------------------------------ reporting helpers
AXES = [('+x',(1,0,0)), ('-x',(-1,0,0)), ('+y',(0,1,0)), ('-y',(0,-1,0)),
        ('+z',(0,0,1)), ('-z',(0,0,-1))]
MEAN = {'+x':'pelvis +x (FORWARD / robot front)',
        '-x':'pelvis -x (BACKWARD)',
        '+y':'pelvis +y (LEFT)',
        '-y':'pelvis -y (RIGHT)',
        '+z':'pelvis +z (UP)',
        '-z':'pelvis -z (DOWN)'}

def nearest(d):
    d = np.asarray(d, float); d = d/np.linalg.norm(d)
    best, bang = None, 1e9
    for nm, v in AXES:
        ang = np.degrees(np.arccos(np.clip(np.dot(d, np.array(v,float)), -1, 1)))
        if ang < bang: best, bang = nm, ang
    return d, best, bang

def describe(d, label, indent='    '):
    d, best, bang = nearest(d)
    print(f"{indent}{label:22s} = [{d[0]:+.6f} {d[1]:+.6f} {d[2]:+.6f}]"
          f"  -> nearest {MEAN[best]}, off by {bang:.3f} deg")
    return best, bang

def rot_axis_angle(R):
    r = Rot.from_matrix(R)
    v = r.as_rotvec(); n = np.linalg.norm(v)
    return (v/n if n > 1e-12 else np.zeros(3)), np.degrees(r.magnitude())

def mirror_err(Rl, Rr):
    M = np.diag([1.0,-1.0,1.0])
    return np.degrees(Rot.from_matrix((M @ Rl @ M).T @ Rr).magnitude())

def emit_R(name, R):
    print(name + " = [")
    for r in R: print("  [" + ", ".join(f"{v:.8f}" for v in r) + "],")
    print("]")

# ------------------------------------------------------------------ load robots
raw = open(TG2P_URDF).read()
rewritten, nsub = apply_launch_rewrite(raw)
open(REWRITTEN, 'w').write(rewritten)
print("="*110)
print("TG2P launch rewrite (real_robot.launch.py): body_yaw_joint revolute->fixed, n_substitutions =", nsub)
tg = parse_urdf(REWRITTEN)
xr = parse_urdf(XR1_URDF)
print("  body_yaw_joint type: source =", parse_urdf(TG2P_URDF)['body_yaw_joint']['type'],
      "-> after rewrite =", tg['body_yaw_joint']['type'])
print("  source URDF used  :", TG2P_URDF)
print("  xr1 URDF used     :", XR1_URDF)
print("="*110)

CHAINS = {}
for tag, js, base in [('tg2p', tg, 'pelvis'), ('xr1', xr, 'base_link')]:
    for side in ('left','right'):
        CHAINS[(tag,side)] = chain_to(js, base, f'{side}_tcp_link')
for k, ch in CHAINS.items():
    print(f"{k[0]:5s} {k[1]:5s} ({len(ch)} joints): " + " -> ".join(j['name'] for j in ch))
print("="*110)

# ================================================================ 1. ZERO POSE
print("\n" + "#"*110)
print("# 1. IDENTITY / ZERO POSE  (every joint angle = 0)")
print("#"*110)
ZERO_R, ZERO_T = {}, {}
for tag in ('tg2p','xr1'):
    for side in ('left','right'):
        T = fk(CHAINS[(tag,side)], {})
        ZERO_R[(tag,side)] = T[:3,:3]; ZERO_T[(tag,side)] = T
        ax, ang = rot_axis_angle(T[:3,:3])
        print(f"\n--- {tag} {side}: {tag} base -> {side}_tcp_link ---")
        print("  translation [m] :", np.round(T[:3,3],6))
        print("  R (3x3):")
        for row in T[:3,:3]: print("      [" + " ".join(f"{v:+.6f}" for v in row) + "]")
        print(f"  axis-angle repr : axis=[{ax[0]:+.5f} {ax[1]:+.5f} {ax[2]:+.5f}]  angle={ang:.4f} deg")

# ================================================================ 2. TELEOP POSES
print("\n" + "#"*110)
print("# 2. TELEOP POSES  (chosen by me -- rationale printed below)")
print("#"*110)
print("""
POSE (a) "forward reach, elbow slightly bent" -- the common operating posture:
    shoulder_pitch = -1.00 rad  : swings the arm from 'hanging straight down' (the
                                  zero pose) forward to ~57 deg from vertical, i.e. the
                                  hand ends up out in front, slightly below shoulder level.
    shoulder_roll  = +0.10 / -0.10 rad : small natural abduction (proper L/R mirror).
    shoulder_yaw   =  0.00 rad
    elbow_pitch    = +0.50 rad  : ~29 deg of elbow flexion ('slightly bent').
    wrist_pitch    = -0.75 rad  : pitches the hand back so the tool approach axis (-z)
                                  points forward and ~18 deg downward -- the intuitive
                                  'hand held out in front, palm angled down' posture.
    wrist_roll     =  0.00 rad
    net hand pitch about pelvis y = -1.25 rad = -71.6 deg.

POSE (b) "elbow ~60 deg + wrist roll ~90 deg" (task-requested second posture):
    identical to (a) except  elbow_pitch = +1.0472 rad (60 deg)  and
                             wrist_roll  = +1.5708 rad (90 deg).
""")
POSE_A_L = {'body_yaw_joint':0.0,
            'shoulder_pitch_l_joint':-1.00, 'shoulder_roll_l_joint':+0.10,
            'shoulder_yaw_l_joint':0.0,     'elbow_pitch_l_joint':+0.50,
            'elbow_yaw_l_joint':0.0,        'wrist_pitch_l_joint':-0.75,
            'wrist_roll_l_joint':0.0}
POSE_A_R = {'body_yaw_joint':0.0,
            'shoulder_pitch_r_joint':-1.00, 'shoulder_roll_r_joint':-0.10,
            'shoulder_yaw_r_joint':0.0,     'elbow_pitch_r_joint':+0.50,
            'elbow_yaw_r_joint':0.0,        'wrist_pitch_r_joint':-0.75,
            'wrist_roll_r_joint':0.0}
POSE_A_R_IDENT = {'body_yaw_joint':0.0,
            'shoulder_pitch_r_joint':-1.00, 'shoulder_roll_r_joint':+0.10,
            'shoulder_yaw_r_joint':0.0,     'elbow_pitch_r_joint':+0.50,
            'elbow_yaw_r_joint':0.0,        'wrist_pitch_r_joint':-0.75,
            'wrist_roll_r_joint':0.0}
POSE_B_L = dict(POSE_A_L, elbow_pitch_l_joint=+1.0472, wrist_roll_l_joint=+1.5708)
POSE_B_R = dict(POSE_A_R, elbow_pitch_r_joint=+1.0472, wrist_roll_r_joint=+1.5708)

def show_pose(label, tag, side, q):
    ch = CHAINS[(tag,side)]
    T = fk(ch, q)
    print(f"\n--- {label} : {tag} {side} ---")
    print("  q [rad] : " + ", ".join(f"{n}={q[n]:+.4f}" for n in rev_names(ch) if n in q))
    print("  tcp position [m] :", np.round(T[:3,3],6))
    print("  R (3x3):")
    for row in T[:3,:3]: print("      [" + " ".join(f"{v:+.6f}" for v in row) + "]")
    return T

POSES = {}
for side, q in (('left',POSE_A_L), ('right',POSE_A_R)):
    POSES[('A','tg2p',side)] = show_pose("POSE (a) forward reach, elbow 29 deg", 'tg2p', side, q)
for side, q in (('left',POSE_B_L), ('right',POSE_B_R)):
    POSES[('B','tg2p',side)] = show_pose("POSE (b) elbow 60 deg, wrist roll 90 deg", 'tg2p', side, q)
POSES[('A','tg2p','right-ident')] = show_pose(
    "POSE (a) with IDENTICAL joint values on the right arm", 'tg2p','right', POSE_A_R_IDENT)

SH = {'left': np.array([0.0, 0.1444, 0.37712]), 'right': np.array([0.0,-0.1444,0.37712])}
for lbl, pk in (("(a)",'A'), ("(b)",'B')):
    print(f"\n  pose {lbl} shoulder->tcp reach vector [m]:")
    for side in ('left','right'):
        print(f"    {side:5s}: {np.round(POSES[(pk,'tg2p',side)][:3,3]-SH[side],6)}"
              f"   |reach| = {np.linalg.norm(POSES[(pk,'tg2p',side)][:3,3]-SH[side]):.6f} m")

# ================================================================ 3. PUSH MAPPING
print("\n" + "#"*110)
print("# 3. KEY RESULT -- WHERE DOES 'PUSH THE HANDLE FORWARD' GO?")
print("#    R columns = tool-frame axes expressed in the pelvis frame (R[:,i] = tool axis i in pelvis)")
print("#"*110)
for side in ('left','right'):
    R = POSES[('A','tg2p',side)][:3,:3]
    print(f"\n================ tg2p {side} arm, pose (a) ================")
    print("  R columns (tool axis -> pelvis-frame direction):")
    describe(R[:,0], 'tool +x')
    describe(R[:,1], 'tool +y')
    describe(R[:,2], 'tool +z')
    print("  R rows (inverse view: which tool-frame vector produces pelvis +x / +y / +z):")
    describe(R.T[:,0], 'pelvis +x = R^T e_x  from tool')
    describe(R.T[:,1], 'pelvis +y = R^T e_y  from tool')
    describe(R.T[:,2], 'pelvis +z = R^T e_z  from tool')
    print("  Signed candidate table for 'handle pushed in direction v' (v in tool frame -> motion in pelvis):")
    for nm, v in AXES:
        describe(R @ np.array(v,float), f'v = tool {nm}', indent='    ')

print("\n  >>> SUMMARY for the two candidates named in the task:")
for side in ('left','right'):
    R = POSES[('A','tg2p',side)][:3,:3]
    print(f"    tg2p {side}:")
    for nm in ('+x','-x'):
        d, best, bang = nearest(R @ np.array(dict(AXES)[nm],float))
        print(f"       tool {nm} -> [{d[0]:+.4f} {d[1]:+.4f} {d[2]:+.4f}]  = {MEAN[best]}"
              f"  (off by {bang:.2f} deg)")

# ================================================================ 4. LEFT/RIGHT
print("\n" + "#"*110)
print("# 4. LEFT vs RIGHT SYMMETRY (same tool-frame vector v applied to both arms)")
print("#"*110)
Rl = POSES[('A','tg2p','left')][:3,:3]
Rr_mir = POSES[('A','tg2p','right')][:3,:3]
Rr_id  = POSES[('A','tg2p','right-ident')][:3,:3]
M = np.diag([1.0,-1.0,1.0])
def symmetry_table(Rl, Rr, title):
    print(f"\n{title}")
    for nm, v in AXES:
        v = np.array(v,float); dl, dr = Rl@v, Rr@v
        pred = M @ Rl @ M @ v          # what R_r would be if the arms were exact y-mirrors
        ang = np.degrees(np.arccos(np.clip(np.dot(pred, dr), -1, 1)))
        same_y = (np.sign(dl[1]) == np.sign(dr[1])) and abs(dl[1]) > 1e-3
        kind = "SAME-DIRECTION in y (both arms drift to the same side)" if same_y \
               else "y-MIRRORED (arms open/close symmetrically)"
        print(f"  v = tool {nm:3s}:  left  -> [{dl[0]:+.6f} {dl[1]:+.6f} {dl[2]:+.6f}]")
        print(f"                right -> [{dr[0]:+.6f} {dr[1]:+.6f} {dr[2]:+.6f}]"
              f"   ; y-mirror prediction M R_l M v = [{pred[0]:+.6f} {pred[1]:+.6f} {pred[2]:+.6f}]"
              f"  (diff {ang:.6f} deg)  =>  {kind}")

symmetry_table(Rl, Rr_mir, "(a) PROPERLY MIRRORED joint values (shoulder_roll = +0.10 left / -0.10 right):")
print(f"\n  Global: R_right vs y-mirror(R_left) = {mirror_err(Rl,Rr_mir):.6f} deg"
      "   ->  R_right == diag(1,-1,1) * R_left * diag(1,-1,1) EXACTLY")
symmetry_table(Rl, Rr_id, "(b) IDENTICAL joint values on both arms (naive 'same numbers on both sides' retargeting):")
print(f"\n  Global: R_right vs y-mirror(R_left) = {mirror_err(Rl,Rr_id):.6f} deg"
      "   -> NOT mirrors; the identical shoulder_roll=+0.10 breaks symmetry")
print("\n  Note on reading the table: because R_r == M R_l M exactly (case a), the right-arm motion is")
print("  M R_l M v.  For v with zero y component (tool +-x, tool +-z) M v = v, so the two arms move as")
print("  exact y-mirrors.  For v = tool +-y, M flips the sign of v first, so the y-component of the")
print("  resulting pelvis motion has the SAME sign on both arms -- both hands drift to the same side.")

# ================================================================ 5. TG2P vs XR1
print("\n" + "#"*110)
print("# 5. TG2P vs XR1 -- same IK objective, same semantic target on BOTH robots")
print("#"*110)

print("  residual = [pos_err, 0.5*(elbow - 1.0472 rad), 0.05*q_others], seed = q = 0")
ELBOW = {'tg2p':'elbow_pitch', 'xr1':'arm_4'}
def shoulder_of(tag, side):
    if tag == 'tg2p':
        return np.array([0.0, 0.1444 if side=='left' else -0.1444, 0.37712])
    return np.array([-0.04024, 0.12526 if side=='left' else -0.12527, 0.44164+0.5719])

def reach_at_60(tag, side):
    """|tcp - shoulder| when the elbow is bent exactly 60 deg and everything else is 0."""
    ch = CHAINS[(tag,side)]; rn = rev_names(ch)
    ei = [i for i,n in enumerate(rn) if ELBOW[tag] in n][0]
    q = {n: 0.0 for n in rn}; q[rn[ei]] = 1.0472
    T = fk(ch, q)
    return np.linalg.norm(T[:3,3] - shoulder_of(tag, side)), ei

def ik(tag, side, offset):
    ch = CHAINS[(tag,side)]; rn = rev_names(ch)
    ei = [i for i,n in enumerate(rn) if ELBOW[tag] in n][0]
    tgt = shoulder_of(tag, side) + np.array(offset, float)
    def res(q):
        T = fk(ch, dict(zip(rn,q)))
        r = np.zeros(4+len(rn))
        r[0:3] = T[:3,3] - tgt
        r[3]   = 0.5*(q[ei] - 1.0472)
        r[4:]  = 0.05*q
        return r
    rng = np.random.default_rng(0)
    seeds = [np.zeros(len(rn))]
    for _ in range(24):
        seeds.append(rng.uniform(-1.2, 1.2, len(rn)))
    best = None
    for s0 in seeds:
        for m in ('lm','trf'):
            try: sol = least_squares(res, s0, method=m, max_nfev=40000)
            except Exception: continue
            T = fk(ch, dict(zip(rn, sol.x)))
            e = np.linalg.norm(T[:3,3]-tgt)
            if best is None or e < best[2]: best = (dict(zip(rn,sol.x)), T, e, rn, ei)
    return best

DIR = np.array([0.95, 0.0, -0.31]); DIR = DIR/np.linalg.norm(DIR)   # 18 deg below horizontal
print("\n  distance = 100% of EACH robot's own reach when its elbow is at 60 deg"
      " (this is the largest forward reach that a 60-deg elbow allows),\n"
      "  direction = " + str(np.round(DIR,5)) + " (18 deg below horizontal).\n"
      "  Consequences: both robots end up with elbow = 60.0 deg and residual ~0, but the two hands")
print("  sit at DIFFERENT distances because the arms have different link lengths.  This is the")
print("  'same posture, each robot's own geometry' comparison.")
for tag in ('tg2p','xr1'):
    r60, _ = reach_at_60(tag, 'left')
    print(f"    {tag}: reach at elbow=60deg = {r60:.6f} m")
OFFSETS = {}
for tag in ('tg2p','xr1'):
    r60, _ = reach_at_60(tag, 'left')
    OFFSETS[tag] = tuple(DIR * r60)
IK_R, IK_Q = {}, {}
for tag in ('tg2p','xr1'):
    for side in ('left','right'):
        q,T,err,rn,ei = ik(tag, side, OFFSETS[tag])
        IK_R[(tag,side)] = T[:3,:3]; IK_Q[(tag,side)] = (q,rn,ei,err)
        print(f"\n--- {tag} {side}  (position residual {err*1000:.3f} mm) ---")
        print("  q [rad] : " + ", ".join(f"{n}={q[n]:+.4f}" for n in rn))
        print(f"  elbow '{rn[ei]}' = {q[rn[ei]]:+.4f} rad = {np.degrees(q[rn[ei]]):.1f} deg")
        print("  tcp position [m] :", np.round(T[:3,3],6))
        print("  R (3x3):")
        for row in T[:3,:3]: print("      [" + " ".join(f"{v:+.6f}" for v in row) + "]")
        describe(T[:3,0], 'tool +x')
        describe(T[:3,2], 'tool +z')

print("\n--- Relative rotation  R_xr1^-1 * R_tg2p  (matched reach pose on both robots) ---")
REL = {}
for side in ('left','right'):
    Rrel = IK_R[('xr1',side)].T @ IK_R[('tg2p',side)]
    REL[side] = Rrel
    ax, ang = rot_axis_angle(Rrel)
    print(f"  {side:5s}: axis=[{ax[0]:+.5f} {ax[1]:+.5f} {ax[2]:+.5f}]   angle = {ang:.4f} deg")
    print("          Rrel =")
    for r in Rrel: print("            [" + " ".join(f"{v:+.6f}" for v in r) + "]")

print("\n--- SENSITIVITY: how much of the number above is pose-choice / IK-branch ambiguity? ---")
print("  A 7-DOF arm is redundant, so 'the' teleop pose is not unique.  Sweep the pose choice and")
print("  watch the relative-rotation angle:")
def ik_w(tag, side, offset, w_elbow):
    ch = CHAINS[(tag,side)]; rn = rev_names(ch)
    ei = [i for i,n in enumerate(rn) if ELBOW[tag] in n][0]
    tgt = shoulder_of(tag, side) + np.array(offset, float)
    def res(q):
        T = fk(ch, dict(zip(rn,q)))
        r = np.zeros(4+len(rn)); r[0:3] = T[:3,3] - tgt
        r[3] = w_elbow*(q[ei] - 1.0472); r[4:] = 0.05*q
        return r
    rng = np.random.default_rng(0)
    best = None
    for s0 in [np.zeros(len(rn))] + [rng.uniform(-1.2,1.2,len(rn)) for _ in range(12)]:
        for m in ('lm','trf'):
            try: sol = least_squares(res, s0, method=m, max_nfev=40000)
            except Exception: continue
            T = fk(ch, dict(zip(rn, sol.x))); e = np.linalg.norm(T[:3,3]-tgt)
            if best is None or e < best[2]: best = (dict(zip(rn,sol.x)), T, e)
    return best

CASES = []
for w in (0.0, 0.25, 0.5):
    Rl_ = ik_w('tg2p','left',  OFFSETS['tg2p'], w)[1][:3,:3]
    Rx_ = ik_w('xr1','left',   OFFSETS['xr1'],  w)[1][:3,:3]
    Rr_t = ik_w('tg2p','right',OFFSETS['tg2p'], w)[1][:3,:3]
    Rr_x = ik_w('xr1','right', OFFSETS['xr1'],  w)[1][:3,:3]
    _, al = rot_axis_angle(Rx_.T @ Rl_); _, ar = rot_axis_angle(Rr_x.T @ Rr_t)
    el_l = ik_w('tg2p','left',OFFSETS['tg2p'],w)
    print(f"  elbow-goal weight {w:4.2f} : left angle = {al:7.3f} deg , right angle = {ar:7.3f} deg"
          f"   (tg2p residual {el_l[2]*1000:.2f} mm)")
Rt_hand = {'left': POSES[('A','tg2p','left')][:3,:3], 'right': POSES[('A','tg2p','right')][:3,:3]}
for side in ('left','right'):
    _, a = rot_axis_angle(IK_R[('xr1',side)].T @ Rt_hand[side])
    print(f"  tg2p hand-chosen pose (a), reach 0.622 m; xr1 IK-matched   [{side}] : {a:7.3f} deg")
for side in ('left','right'):
    _, a = rot_axis_angle(ZERO_R[('xr1',side)].T @ ZERO_R[('tg2p',side)])
    print(f"  both robots at IDENTITY pose (no pose choice at all) [{side}] : {a:7.3f} deg")

print("\n--- Cross-check: hand-chosen tg2p pose (a) vs the IK-matched xr1 pose ---")
for side in ('left','right'):
    ax, ang = rot_axis_angle(IK_R[('xr1',side)].T @ POSES[('A','tg2p',side)][:3,:3])
    print(f"  {side:5s}: axis=[{ax[0]:+.5f} {ax[1]:+.5f} {ax[2]:+.5f}]   angle = {ang:.4f} deg")

print("\n--- Same comparison at each robot's IDENTITY pose ---")
for side in ('left','right'):
    ax, ang = rot_axis_angle(ZERO_R[('xr1',side)].T @ ZERO_R[('tg2p',side)])
    print(f"  {side:5s}: axis=[{ax[0]:+.5f} {ax[1]:+.5f} {ax[2]:+.5f}]   angle = {ang:.4f} deg")

print("\n--- Are the two arms of each robot exact y-mirrors? (matched pose) ---")
for tag in ('tg2p','xr1'):
    print(f"  {tag:5s}: R_right vs y-mirror(R_left) -> {mirror_err(IK_R[(tag,'left')], IK_R[(tag,'right')]):.4f} deg")

# ================================================================ machine-readable
print("\n" + "#"*110)
print("# MACHINE-READABLE SUMMARY")
print("#"*110)
emit_R("tg2p_left_R_identity_pose",  ZERO_R[('tg2p','left')])
emit_R("tg2p_right_R_identity_pose", ZERO_R[('tg2p','right')])
emit_R("xr1_left_R_identity_pose",   ZERO_R[('xr1','left')])
emit_R("xr1_right_R_identity_pose",  ZERO_R[('xr1','right')])
emit_R("tg2p_left_R_teleop_pose_a",  POSES[('A','tg2p','left')][:3,:3])
emit_R("tg2p_right_R_teleop_pose_a", POSES[('A','tg2p','right')][:3,:3])
emit_R("tg2p_left_R_teleop_pose_b",  POSES[('B','tg2p','left')][:3,:3])
emit_R("tg2p_right_R_teleop_pose_b", POSES[('B','tg2p','right')][:3,:3])
emit_R("xr1_left_R_teleop_pose",     IK_R[('xr1','left')])
emit_R("xr1_right_R_teleop_pose",    IK_R[('xr1','right')])
for side in ('left','right'):
    ax, ang = rot_axis_angle(REL[side])
    print(f"rel_xr1inv_tg2p_{side}: axis=[{ax[0]:.6f}, {ax[1]:.6f}, {ax[2]:.6f}] angle_deg={ang:.6f}")
print("push_forward_left_tool_plus_x  ->", np.round(nearest(POSES[('A','tg2p','left')][:3,:3][:,0])[0],6),
      nearest(POSES[('A','tg2p','left')][:3,:3][:,0])[1])
print("push_forward_left_tool_minus_x ->", np.round(nearest(POSES[('A','tg2p','left')][:3,:3][:,-1]*0+
      POSES[('A','tg2p','left')][:3,:3] @ np.array([-1.,0,0]))[0],6),
      nearest(POSES[('A','tg2p','left')][:3,:3] @ np.array([-1.,0,0]))[1])
print("pelvis_fwd_comes_from_tool_left  =", np.round(POSES[('A','tg2p','left')][:3,:3].T[:,0],6),
      nearest(POSES[('A','tg2p','left')][:3,:3].T[:,0])[1])
print("pelvis_fwd_comes_from_tool_right =", np.round(POSES[('A','tg2p','right')][:3,:3].T[:,0],6),
      nearest(POSES[('A','tg2p','right')][:3,:3].T[:,0])[1])
