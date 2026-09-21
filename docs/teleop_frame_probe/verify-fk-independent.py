#!/usr/bin/env python3
"""Independent re-derivation of pelvis -> left_tcp_link FK for Tiangong2 Pro.

Written from scratch: minimal hand-rolled XML scan, hand-rolled rpy->R and
Rodrigues, explicit 4x4 chain multiply.  No scipy, no urdf_parser, no reuse of
the other agent's code.
"""
import math
import sys
import xml.etree.ElementTree as ET

URDF = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/ws/src/tiangong2pro_urdf/urdf/tiangong2.0_pro_urdf.urdf"


def rpy_to_R(r, p, y):
    """URDF/SDF convention: fixed-axis (extrinsic) roll-pitch-yaw about the
    parent frame's x, then y, then z.  Equivalently R = Rz(y) @ Ry(p) @ Rx(r)."""
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = [[1, 0, 0], [0, cr, -sr], [0, sr, cr]]
    Ry = [[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]
    Rz = [[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]
    return matmul(matmul(Rz, Ry), Rx)


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]


def axis_angle_R(axis, theta):
    """Rodrigues, explicit."""
    n = math.sqrt(sum(a * a for a in axis))
    if n < 1e-15:
        return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    x, y, z = [a / n for a in axis]
    c, s, C = math.cos(theta), math.sin(theta), 1 - math.cos(theta)
    return [
        [x * x * C + c,     x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, y * y * C + c,     y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
    ]


def T(R, t):
    return [[R[0][0], R[0][1], R[0][2], t[0]],
            [R[1][0], R[1][1], R[1][2], t[1]],
            [R[2][0], R[2][1], R[2][2], t[2]],
            [0, 0, 0, 1]]


def mul44(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)]
            for i in range(4)]


def parse(path):
    root = ET.parse(path).getroot()
    joints = {}
    for j in root.findall("joint"):
        name = j.get("name")
        par = j.find("parent").get("link")
        chi = j.find("child").get("link")
        typ = j.get("type")
        o = j.find("origin")
        xyz = [0.0, 0.0, 0.0]
        rpy = [0.0, 0.0, 0.0]
        if o is not None:
            if o.get("xyz"):
                xyz = [float(v) for v in o.get("xyz").split()]
            if o.get("rpy"):
                rpy = [float(v) for v in o.get("rpy").split()]
        ax = [0.0, 0.0, 1.0]
        a = j.find("axis")
        if a is not None and a.get("xyz"):
            ax = [float(v) for v in a.get("xyz").split()]
        joints[name] = dict(name=name, parent=par, child=chi, type=typ,
                            xyz=xyz, rpy=rpy, axis=ax)
    return joints


def chain_to(joints, tip_link):
    by_child = {j["child"]: j for j in joints.values()}
    ch, cur = [], tip_link
    while cur in by_child:
        j = by_child[cur]
        ch.append(j)
        cur = j["parent"]
    ch.reverse()
    return cur, ch  # root link name, ordered root->tip


def fk(joints, tip_link, q):
    base, ch = chain_to(joints, tip_link)
    Tcur = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    for j in ch:
        R = rpy_to_R(*j["rpy"])
        Tcur = mul44(Tcur, T(R, j["xyz"]))
        if j["type"] in ("revolute", "continuous"):
            th = q.get(j["name"], 0.0)
            # joint rotation is expressed in the CHILD frame's own axis,
            # applied at the joint origin AFTER the origin transform.
            Tcur = mul44(Tcur, T(axis_angle_R(j["axis"], th), [0, 0, 0]))
    return Tcur, base, [j["name"] for j in ch]


def R_of(Tm):
    return [row[:3] for row in Tm[:3]]


def main():
    joints = parse(URDF)
    Tm, base, names = fk(joints, "left_tcp_link", {})
    R = R_of(Tm)
    t = [Tm[i][3] for i in range(3)]
    print("URDF   :", URDF)
    print("base   :", base)
    print("chain  :", " -> ".join(names))
    print("joint types:", [(j["name"], j["type"]) for j in
                           chain_to(joints, "left_tcp_link")[1]])
    print()
    print("t = [% .6f % .6f % .6f]" % tuple(t))
    print("R =")
    for row in R:
        print("    [%+.8f %+.8f %+.8f]" % tuple(row))
    # axis-angle
    ang = math.acos(max(-1.0, min(1.0, (R[0][0] + R[1][1] + R[2][2] - 1) / 2)))
    if abs(math.sin(ang)) > 1e-6:
        ax = [(R[2][1] - R[1][2]) / (2 * math.sin(ang)),
              (R[0][2] - R[2][0]) / (2 * math.sin(ang)),
              (R[1][0] - R[0][1]) / (2 * math.sin(ang))]
    else:
        ax = [1, 0, 0]
    print("axis-angle: axis=[%+.5f %+.5f %+.5f] angle=%.4f deg" %
          (ax[0], ax[1], ax[2], math.degrees(ang)))

    # ---- compare against the other agent's numbers ----
    ref_t = [0.0, 0.2686, -0.262288]
    ref_R = [[1.0, 0.0, 0.0],
             [0.0, 0.99619474, -0.08715528],
             [0.0, 0.08715528, 0.99619474]]
    dt = max(abs(t[i] - ref_t[i]) for i in range(3))
    dR = max(abs(R[i][j] - ref_R[i][j]) for i in range(3) for j in range(3))
    print()
    print("max |dt| vs reference = %.3e  -> %s" % (dt, "OK" if dt < 1e-3 else "MISMATCH"))
    print("max |dR| vs reference = %.3e  -> %s" % (dR, "OK" if dR < 1e-3 else "MISMATCH"))

    # cross-check with the rewritten URDF (body_yaw revolute->fixed);
    # at q=0 a revolute joint contributes identity so R must be identical.
    alt = "/home/nibs/.claude/jobs/77601337/tmp/tg2p_after_launch_rewrite.urdf"
    try:
        j2 = parse(alt)
        Tm2, base2, names2 = fk(j2, "left_tcp_link", {})
        R2 = R_of(Tm2)
        t2 = [Tm2[i][3] for i in range(3)]
        print()
        print("rewritten-URDF cross-check: types =",
              [x["type"] for x in chain_to(j2, "left_tcp_link")[1]])
        print("  max |dt| = %.3e   max |dR| = %.3e" %
              (max(abs(t[i] - t2[i]) for i in range(3)),
               max(abs(R[i][j] - R2[i][j]) for i in range(3) for j in range(3))))
    except Exception as e:
        print("  (could not cross-check rewritten URDF: %s)" % e)


main()
