/* AirDive • Orthographic illustration of a two-link arm and parallel gripper.
   Coordinates are in scene units. This is an explainer, not an evaluation log. */
(() => {
  'use strict';
  const PI = Math.PI, tau = PI * 2, pitch = .44, up = Math.sqrt(1 - pitch ** 2);
  const ox = 763, oy = 558, side = 82;
  const source = [161, 73], target = [437, 280], home = [293, -40, 347];
  const base = [ox, 0, 146], level = 208;
  const mix = (a, b, t) => a + (b - a) * t;
  const lerp = (a, b, t) => a.map((n, i) => mix(n, b[i], t));
  const ease = t => {
    t = Math.max(0, Math.min(1, t));
    return t * t * t * (10 + t * (6 * t - 15));
  };
  const project = ([x, y, z]) => [x, oy + y * pitch - z * up];
  // Orthogonal work surface axes. Positive v faces left and toward the camera.
  const local = (p, u, v, z) => [p[0] + .8 * u - .6 * v, p[1] + .6 * u + .8 * v, z];
  const carry = t => {
    const pos = lerp(source, target, ease((t - .488) / .212));
    return [...pos, level + 152 * (ease((t - .43) / .108) - ease((t - .655) / .119))];
  };
  function sample(t) {
    const stage = (a, b) => ease((t - a) / (b - a));
    let wrist;
    if (t <= .35) {
      wrist = lerp(home, [...source, 312], stage(0, .18));
      wrist[2] -= 104 * stage(.18, .35);
    } else if (t < .84) {
      wrist = carry(t);
    } else {
      wrist = [...lerp(target, home, stage(.878, 1)), mix(level, home[2], stage(.84, .942))];
    }
    // Solve the shoulder and elbow in the vertical plane through the wrist.
    const dx = wrist[0] - ox, dy = wrist[1], dz = wrist[2] - base[2];
    const r = Math.hypot(dx, dy), d = Math.hypot(r, dz);
    const a = 373, b = 388;
    const theta = Math.atan2(dz, r) + Math.acos((a * a + d * d - b * b) / (2 * a * d));
    const k = a * Math.cos(theta) / r;
    const elbow = [ox + k * dx, k * dy, base[2] + a * Math.sin(theta)];
    const box = carry(t);
    box[2] -= level;
    return {
      elbow, wrist, box, yaw: [dx / r, dy / r],
      gap: side / 2 + 23 * (1 - stage(.35, .43) + stage(.774, .84))
    };
  }

  window.drawArm = function drawArm(canvas, t) {
    const c = canvas.getContext('2d'), w = canvas.width, h = canvas.height;
    if (!c || !w || !h) return;
    const scale = Math.min(w / 960, h / 750);
    const {elbow, wrist, box, yaw, gap} = sample(t);
    c.save();
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.clearRect(0, 0, w, h);
    c.translate(w / 2, h / 2);
    c.scale(scale, scale);
    c.translate(-480, -375);
    c.lineJoin = 'round';
    c.lineCap = 'round';

    const fill = color => { c.fillStyle = color; c.fill(); };
    function stroke(color, width = 1) {
      c.strokeStyle = color; c.lineWidth = width; c.stroke();
    }
    function gradient(g, colors) {
      colors.forEach((s, i) => g.addColorStop(i / (colors.length - 1), s));
      return g;
    }
    const linear = (x, y, u, v, ...colors) => gradient(c.createLinearGradient(x, y, u, v), colors);
    function oval(x, y, rx, ry, color, border, size) {
      c.beginPath(); c.ellipse(x, y, rx, ry, 0, 0, tau);
      if (color) fill(color);
      if (border) stroke(border, size);
    }
    function rect(x, y, width, height, r, color) {
      c.beginPath(); c.roundRect(x, y, width, height, r); fill(color);
    }
    function path(points, color, width = 1, face = null) {
      c.beginPath(); c.moveTo(...points[0]);
      for (const p of points.slice(1)) c.lineTo(...p);
      if (face) { c.closePath(); fill(face); }
      if (color) stroke(color, width);
    }
    function shadow(x, y, rx, ry, alpha) {
      c.save(); c.translate(x, y); c.scale(rx, ry);
      const g = c.createRadialGradient(0, 0, 0, 0, 0, 1);
      g.addColorStop(0, 'rgba(11,42,37,' + alpha + ')');
      g.addColorStop(.5, 'rgba(11,42,37,' + alpha * .43 + ')');
      g.addColorStop(1, 'rgba(11,42,37,0)');
      oval(0, 0, 1, 1, g); c.restore();
    }
    function floor() {
      const g = c.createRadialGradient(485, 535, 105, 485, 535, 484);
      g.addColorStop(0, 'rgba(66,114,104,.21)'); g.addColorStop(1, 'rgba(66,114,104,0)');
      const grid = (x, y) => project(local(source, x * 68, y * 68, 0));
      for (let i = -11; i <= 18; i++) {
        path([grid(i, -17), grid(i, 17)], g);
        path([grid(-14, i), grid(18, i)], g);
      }
      for (let i = -3; i <= 12; i += 3) {
        for (let j = -9; j <= 3; j += 3) {
          path([grid(i - .1, j), grid(i + .1, j)], g, 3);
          path([grid(i, j - .1), grid(i, j + .1)], g, 3);
        }
      }
      // Soft ground occlusion and a projected shadow of each section.
      shadow(764, 565, 181, 78, .35);
      shadow(797, 564, 156, 67, .3);
      for (const [a, b] of [[base, elbow], [elbow, wrist]]) {
        for (let i = 0; i < 9; i++) {
          const [x, y, z] = lerp(a, b, i / 9);
          shadow(x + .28 * z, oy + y * pitch - .07 * z, 70 + z * .25, 41 + z * .075, .053);
        }
      }
      const [x, y, z] = box;
      shadow(x + z * .27 + 10, oy + y * pitch - .07 * z, 103 + z * .22, 49 + z * .16, .32);
      shadow(x + 2, oy + y * pitch + 4, 69, 34, .62 * Math.exp(-z / 23));
      shadow(wrist[0] + 27, oy + wrist[1] * pitch, 148, 55, .17);
      for (const point of [source, target]) {
        const dest = point === target;
        const q = (u, v) => project(local(point, u, v, 0));
        path([q(-62,-62), q(-62,62), q(62,62), q(62,-62)], '#49877f6b', 1,
          dest ? '#65d8b953' : '#fefffb32');
        for (const i of [-1, 1]) for (const j of [-1, 1]) {
          path([q(i * 42, j * 66), q(i * 66, j * 66), q(i * 66, j * 42)], '#247766', 3);
        }
        path([q(-14, 0), q(14, 0)], '#247766', 2);
        path([q(0, -14), q(0, 14)], '#247766', 2);
      }
    }

    const shell = ['#b8c9c4','#fbfcf8','#eff0e8','#bac9c7','#6a8986','#415e5a'];
    const ink = ['#112d2c','#43605c','#304945','#142d2b','#0a2120','#284542'];
    const chrome = ['#718b89','#f8fffb','#9fb5b2','#4a6e6d','#b8d2cc','#547371'];
    const mint = ['#348774','#a2fbe0','#62dfbd','#3ccba6','#2ba588','#317967'];
    function tube(x, y, r, h, colors, bottom = r) {
      const b = y + h, ry = r * pitch, by = bottom * pitch;
      const grad = linear(x - bottom, y, x + bottom, y, ...colors);
      c.beginPath(); c.moveTo(x - r, y); c.lineTo(x - bottom, b);
      c.ellipse(x, b, bottom, by, 0, PI, 0, true);
      c.lineTo(x + r, y); c.ellipse(x, y, r, ry, 0, 0, PI, true);
      fill(grad);
      oval(x, y, r, ry, linear(x - r, y, x + r, y, colors[1], colors[2]), '#ffffff55');
    }
    function pedestal() {
      tube(ox, oy - 13, 117, 12, ink);
      tube(ox, oy - 17, 115, 5, chrome);
      tube(ox, oy - 26, 111, 10, shell, 115);
      for (let i = 0; i < 10; i++) {
        const a = i * tau / 10;
        const x = ox + 99 * Math.cos(a), y = oy - 24 + 99 * pitch * Math.sin(a);
        oval(x, y, 6.7, 3.4, '#91a19e', '#fefffc');
        oval(x, y, 4.7, 2.6, '#263c3a');
      }
      tube(ox, oy - 42, 84, 16, ink, 87);
      tube(ox, oy - 48, 83, 6, mint);
      tube(ox, oy - 60, 82, 12, ink);
      tube(ox, oy - 113, 68, 54, shell, 82);
      tube(ox, oy - 123, 67, 13, ink);
      tube(ox, oy - 132, 65, 9, chrome);
    }

    function link(start, end, radius, outer) {
      const [x, y] = project(start), [u, v] = project(end);
      const angle = Math.atan2(v - y, u - x), length = Math.hypot(u - x, v - y);
      c.save(); c.translate(x, y); c.rotate(angle);
      // Keep the illuminated edge facing the light as the arm turns.
      c.scale(1, -1);
      const r = radius, s = .78 * r, n = length;
      function band(x, width, colors, grow = 1) {
        const h = mix(r, s, x / n) * grow;
        rect(x, -h, width, 2 * h, 2, linear(0, -h, 0, h, ...colors));
      }

      c.beginPath(); c.moveTo(4, -r);
      c.bezierCurveTo(n * .35, -r, n * .64, -s, n - 1, -s);
      c.lineTo(n - 1, s);
      c.bezierCurveTo(n * .64, s, n * .35, r, 4, r);
      c.closePath(); stroke("#526b67", 1.4); fill(linear(0, -r, 0, r, ...shell));
      c.save(); c.clip();
      // Interior curved reflection with a restrained accent along the spine.
      path([[0, -r * .62], [n, -s * .62]], '#ffffffb0', 2);
      path([[0, r * .52], [n, s * .52]], '#1c393527', 1.5);
      rect(0, -r, n, 2 * r, 0, linear(0, 0, n, 0, '#18372f9a','#18372f00','#18372f00','#18372f79'));
      c.restore();
      band(55, 13, ink);
      band(68, 5, chrome);
      const trim = n - (outer ? 72 : 87);
      band(trim, 4, chrome);
      band(trim + 4, 18, ink);
      band(trim + 9, 5, mint);
      if (n > 232) {
        const k = Math.min(n - 201, 108);
        const mid = n * .48;
        rect(mid - k/2, -10, k, 19, 10, '#f0fcf99c');
        rect(mid - k/2, -11, k, 18, 9, '#b4c2be');
        rect(mid - k/2 + 2, -10, k - 4, 15, 8, '#344c48');
        if (outer) {
          rect(mid - k/2 + 7, -6.5, k - 14, 7, 3.5, '#87ebca');
        } else {
          for (let f = -k / 2 + 8; f < k / 2 - 6; f += 9) {
            path([[mid + f, 1], [mid + f + 3.5, -6]], '#7e9890', 3);
          }
        }
      }
      c.restore();
    }
    function bearing(point, radius, spin) {
      const [x, y] = project(point);
      const scale = radius / 64;
      const dx = yaw[1] * radius * .49, dy = -yaw[0] * pitch * radius * .49;
      c.save(); c.translate(x, y);
      c.transform(-yaw[0], -yaw[1] * pitch, 0, up, 0, 0);
      c.scale(scale, scale);
      const vx = dx / (-yaw[0] * scale);
      const vy = (dy / scale + vx * yaw[1] * pitch) / up;
      const circle = (r, color, border, width) => oval(0, 0, r, r, color, border, width);
      const rim = linear(-52, -56, 56, 64, ...shell);
      for (let i = -6; i <= 6; i++) oval(vx * i / 6, vy * i / 6, 64, 64, rim);
      c.translate(vx, vy);
      circle(64, linear(-42, -68, 52, 60, '#fffffc','#e7ebe6','#afc1be'), '#f5faf8', 1.5);
      circle(54, linear(-46,-52,43,51, '#506966','#ced8d4','#f9fef9'));
      circle(51, '#0b2422');
      circle(47, linear(-21,-36,30,47, '#37544f','#1e3b38','#102824'), '#446561', 1);
      c.rotate(spin);
      for (let i = 0; i < 6; i++) {
        oval(40,0,2.8,2.8,'#0b2120','#56716d',.9);
        c.rotate(tau / 6);
      }
      circle(32, '#0c2322', '#50706b', 1.3);
      c.beginPath(); c.arc(0, 0, 29, .6, PI * 1.51); stroke('#74e3c2', 3.4);
      circle(23, linear(-12,-20,18,22, '#41635c','#243f3b','#142e2b'));
      rect(-3.7, -19, 7.4, 13, 3.7, '#a5f3d9');
      c.restore();
    }
    function prism(center, u0, v0, u1, v1, z0, z1, faces, edge, width=1) {
      const q = (a, b, h) => project(local(center, a, b, h));
      const p = [q(u0,v0,z1),q(u1,v0,z1),q(u1,v1,z1),q(u0,v1,z1)];
      const l = q(u0,v1,z0), f = q(u1,v1,z0), r = q(u1,v0,z0);
      path([p[3],p[2],f,l], edge, width, faces[1]);
      path([p[2],p[1],r,f], edge, width, faces[2]);
      path(p, edge, width, faces[0]);
    }
    function cube() {
      const half = side / 2, z = box[2];
      const [x,y] = project(box);
      const color = [linear(x-34,y-112,x+40,y-48,'#ffb079','#ff7945'),
        linear(x-50,y-65,x+6,y+26,'#ff7740','#ff5220','#ea4315'),
        linear(x+10,y-45,x+61,y-16,'#d33913','#ae310c')];
      prism(box,-half,-half,half,half,z,z+side,color,'#d449204d',2);
      const top = (i, j) => project(local(box, half * i, half * j, z + side));
      path([top(-1,1),top(1,1),top(1,-1)],'#ffb184',2.2);
      path([top(1,1),project(local(box,half,half,z))],'#ff6b33',1.5);
    }
    const metal = ['#e0e9e5','#abbebc','#698885'];
    const graphite = ['#587873','#284442','#102927'];
    const pad = ['#1a3431','#102725','#0c1e1c'];
    function finger(dir) {
      const f = (offset, width, reach, bottom, top, material) => {
        const i = dir * (gap + offset + width / 2), z = wrist[2] - level;
        prism(wrist,i-width/2,-reach,i+width/2,reach,z+bottom,z+top,material,'#20373441');
      };
      f(6,12,17,20,99,metal);
      f(0,7,14,18,60,pad);
      f(16,4,7,42,82,graphite);
      f(0,25,22,93,115,graphite);
    }
    function tool() {
      const [x,y] = project(wrist), z = wrist[2];
      prism(wrist,-80,-21,80,21,z-98,z-80,graphite,'#284640');
      prism(wrist,-70,-24,70,24,z-81,z-65,metal,'#e1e9e74c');
      prism(wrist,-65,-23,65,23,z-66,z-62,graphite);
      tube(x,y+42,37,15,ink);
      tube(x,y+37,37,6,mint);
      tube(x,y+24,33,14,chrome,37);
      tube(x,y+7,35,18,ink);
    }

    floor();
    pedestal();
    link(base, elbow, 55, false);
    bearing(base, 67, Math.atan2(elbow[2] - base[2], ox - elbow[0]) + .65);
    link(elbow, wrist, 46, true);
    bearing(elbow, 64, Math.atan2(wrist[2] - elbow[2], elbow[0] - wrist[0]));
    finger(-1);
    cube();
    finger(1);
    tool();
    bearing(wrist, 46, -Math.atan2(wrist[2] - elbow[2], elbow[0] - wrist[0]));
    c.restore();
  };
})();
