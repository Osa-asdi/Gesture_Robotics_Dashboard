/*
 * Offline 3D mobile-robot preview.
 * This renderer uses the browser's native WebGL API: no external rendering
 * package, module imports, external textures, or network access are required.
 */
(() => {
  const container = document.getElementById('robotViewport');
  const canvas = document.getElementById('robotCanvas');
  const loading = document.getElementById('robotLoading');
  if (!container || !canvas) return;

  const motionMath = window.GestureRobotMotion;
  if (!motionMath) {
    if (loading) { loading.textContent = 'Robot motion module could not be loaded.'; loading.classList.remove('hidden'); }
    return;
  }

  const fail = (message) => {
    if (loading) {
      loading.textContent = message;
      loading.classList.remove('hidden');
    }
  };

  const gl = canvas.getContext('webgl', {
    alpha: false,
    antialias: true,
    depth: true,
    powerPreference: 'high-performance',
  });
  if (!gl) {
    fail('3D preview is unavailable because WebGL is disabled or unsupported in this browser.');
    return;
  }

  const vertexSource = `
    attribute vec3 aPosition;
    attribute vec3 aNormal;
    uniform mat4 uMvp;
    uniform mat4 uModel;
    varying vec3 vNormal;
    varying vec3 vPosition;
    void main() {
      vec4 worldPosition = uModel * vec4(aPosition, 1.0);
      vPosition = worldPosition.xyz;
      vNormal = normalize(mat3(uModel) * aNormal);
      gl_Position = uMvp * vec4(aPosition, 1.0);
    }
  `;
  const fragmentSource = `
    precision mediump float;
    uniform vec3 uColor;
    varying vec3 vNormal;
    varying vec3 vPosition;
    void main() {
      vec3 normal = normalize(vNormal);
      vec3 lightDirection = normalize(vec3(-0.42, 0.82, 0.38));
      float diffuse = max(dot(normal, lightDirection), 0.0);
      float fill = max(dot(normal, normalize(vec3(0.5, 0.24, -0.7))), 0.0);
      float illumination = 0.43 + diffuse * 0.48 + fill * 0.12;
      vec3 color = uColor * illumination;
      gl_FragColor = vec4(color, 1.0);
    }
  `;

  function compile(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const message = gl.getShaderInfoLog(shader) || 'Unknown shader error';
      gl.deleteShader(shader);
      throw new Error(message);
    }
    return shader;
  }

  let program;
  try {
    program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, vertexSource));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragmentSource));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(program) || 'Could not link WebGL renderer');
    }
  } catch (error) {
    fail(`Could not initialize the offline 3D renderer: ${error.message}`);
    console.error(error);
    return;
  }

  gl.useProgram(program);
  const locations = {
    position: gl.getAttribLocation(program, 'aPosition'),
    normal: gl.getAttribLocation(program, 'aNormal'),
    mvp: gl.getUniformLocation(program, 'uMvp'),
    model: gl.getUniformLocation(program, 'uModel'),
    color: gl.getUniformLocation(program, 'uColor'),
  };

  const identity = () => new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
  function multiply(a, b) {
    const out = new Float32Array(16);
    for (let column = 0; column < 4; column++) {
      for (let row = 0; row < 4; row++) {
        out[column * 4 + row] =
          a[row] * b[column * 4] +
          a[4 + row] * b[column * 4 + 1] +
          a[8 + row] * b[column * 4 + 2] +
          a[12 + row] * b[column * 4 + 3];
      }
    }
    return out;
  }
  function translation(x, y, z) {
    const m = identity(); m[12] = x; m[13] = y; m[14] = z; return m;
  }
  function scaling(x, y, z) {
    const m = identity(); m[0] = x; m[5] = y; m[10] = z; return m;
  }
  function rotateX(angle) {
    const c = Math.cos(angle), s = Math.sin(angle), m = identity();
    m[5] = c; m[6] = s; m[9] = -s; m[10] = c; return m;
  }
  function rotateY(angle) {
    const c = Math.cos(angle), s = Math.sin(angle), m = identity();
    m[0] = c; m[2] = -s; m[8] = s; m[10] = c; return m;
  }
  function rotateZ(angle) {
    const c = Math.cos(angle), s = Math.sin(angle), m = identity();
    m[0] = c; m[1] = s; m[4] = -s; m[5] = c; return m;
  }
  function compose(position, rotation, scale = [1, 1, 1]) {
    let m = translation(position[0], position[1], position[2]);
    m = multiply(m, rotateY(rotation[1] || 0));
    m = multiply(m, rotateX(rotation[0] || 0));
    m = multiply(m, rotateZ(rotation[2] || 0));
    return multiply(m, scaling(scale[0], scale[1], scale[2]));
  }
  function perspective(fov, aspect, near, far) {
    const f = 1 / Math.tan(fov / 2), nf = 1 / (near - far);
    const out = new Float32Array(16);
    out[0] = f / aspect; out[5] = f; out[10] = (far + near) * nf;
    out[11] = -1; out[14] = 2 * far * near * nf;
    return out;
  }
  function normalize(v) {
    const length = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / length, v[1] / length, v[2] / length];
  }
  function cross(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }
  function lookAt(eye, target, up) {
    const z = normalize([eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]]);
    const x = normalize(cross(up, z));
    const y = cross(z, x);
    return new Float32Array([
      x[0], y[0], z[0], 0,
      x[1], y[1], z[1], 0,
      x[2], y[2], z[2], 0,
      -(x[0] * eye[0] + x[1] * eye[1] + x[2] * eye[2]),
      -(y[0] * eye[0] + y[1] * eye[1] + y[2] * eye[2]),
      -(z[0] * eye[0] + z[1] * eye[1] + z[2] * eye[2]), 1,
    ]);
  }
  function hexColor(hex) {
    const value = hex.replace('#', '');
    return [0, 2, 4].map((i) => parseInt(value.slice(i, i + 2), 16) / 255);
  }

  function geometry(vertices, normals, mode = gl.TRIANGLES) {
    const positionBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vertices), gl.STATIC_DRAW);
    const normalBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normalBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(normals), gl.STATIC_DRAW);
    return { positionBuffer, normalBuffer, count: vertices.length / 3, mode };
  }

  function boxGeometry() {
    const faces = [
      { n: [0, 0, 1], p: [[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]] },
      { n: [0, 0, -1], p: [[1,-1,-1],[-1,-1,-1],[-1,1,-1],[1,1,-1]] },
      { n: [1, 0, 0], p: [[1,-1,1],[1,-1,-1],[1,1,-1],[1,1,1]] },
      { n: [-1, 0, 0], p: [[-1,-1,-1],[-1,-1,1],[-1,1,1],[-1,1,-1]] },
      { n: [0, 1, 0], p: [[-1,1,1],[1,1,1],[1,1,-1],[-1,1,-1]] },
      { n: [0, -1, 0], p: [[-1,-1,-1],[1,-1,-1],[1,-1,1],[-1,-1,1]] },
    ];
    const verts = [], norms = [];
    for (const face of faces) {
      for (const index of [0, 1, 2, 0, 2, 3]) {
        verts.push(...face.p[index]); norms.push(...face.n);
      }
    }
    return geometry(verts, norms);
  }
  function cylinderGeometry(segments = 28) {
    const verts = [], norms = [];
    for (let i = 0; i < segments; i++) {
      const a = (i / segments) * Math.PI * 2;
      const b = ((i + 1) / segments) * Math.PI * 2;
      const p0 = [Math.cos(a), -1, Math.sin(a)], p1 = [Math.cos(b), -1, Math.sin(b)];
      const p2 = [Math.cos(b), 1, Math.sin(b)], p3 = [Math.cos(a), 1, Math.sin(a)];
      const n0 = [Math.cos(a), 0, Math.sin(a)], n1 = [Math.cos(b), 0, Math.sin(b)];
      for (const [p, n] of [[p0,n0],[p1,n1],[p2,n1],[p0,n0],[p2,n1],[p3,n0]]) { verts.push(...p); norms.push(...n); }
      for (const [p, n] of [ [[0,-1,0],[0,-1,0]], [p1,[0,-1,0]], [p0,[0,-1,0]], [[0,1,0],[0,1,0]], [p3,[0,1,0]], [p2,[0,1,0]] ]) { verts.push(...p); norms.push(...n); }
    }
    return geometry(verts, norms);
  }
  function sphereGeometry(rows = 12, columns = 18) {
    const verts = [], norms = [];
    for (let row = 0; row < rows; row++) {
      const p0 = row * Math.PI / rows, p1 = (row + 1) * Math.PI / rows;
      for (let col = 0; col < columns; col++) {
        const t0 = col * Math.PI * 2 / columns, t1 = (col + 1) * Math.PI * 2 / columns;
        const point = (p, t) => [Math.sin(p) * Math.cos(t), Math.cos(p), Math.sin(p) * Math.sin(t)];
        const a = point(p0,t0), b = point(p1,t0), c = point(p1,t1), d = point(p0,t1);
        for (const p of [a,b,c,a,c,d]) { verts.push(...p); norms.push(...p); }
      }
    }
    return geometry(verts, norms);
  }

  const box = boxGeometry();
  const cylinder = cylinderGeometry();
  const sphere = sphereGeometry();
  const meshes = [];
  function addBox(size, position, color, rotation = [0, 0, 0]) {
    meshes.push({ geo: box, color: hexColor(color), local: compose(position, rotation, size.map((n) => n / 2)) });
  }
  function addCylinder(radius, depth, position, color, rotation = [0, 0, 0]) {
    meshes.push({ geo: cylinder, color: hexColor(color), local: compose(position, rotation, [radius, depth / 2, radius]) });
  }
  function addSphere(radius, position, color) {
    meshes.push({ geo: sphere, color: hexColor(color), local: compose(position, [0, 0, 0], [radius, radius, radius]) });
  }

  // Ground pad and subtle grid.
  addBox([60, 0.08, 60], [0, -0.08, 0], '#f1f5fa');
  const gridVertices = [], gridNormals = [];
  for (let i = -20; i <= 20; i++) {
    gridVertices.push(i, -0.035, -20, i, -0.035, 20, -20, -0.035, i, 20, -0.035, i);
    for (let j = 0; j < 4; j++) gridNormals.push(0, 1, 0);
  }
  const gridGeo = geometry(gridVertices, gridNormals, gl.LINES);

  // A compact four-wheel mobile robot. Its front faces local negative Z.
  addBox([2.25,.34,3.05],[0,.68,0],'#2865bd');
  addBox([1.84,.14,2.55],[0,.91,.02],'#6d9fe5');
  addBox([1.23,.74,1.14],[0,1.31,.42],'#1c2a3c');
  addBox([1.06,.39,.035],[0,1.37,-.17],'#b8d3ef',[-.13,0,0]);
  addBox([1.45,.12,.22],[0,.97,-1.18],'#1c2a3c');
  addBox([1.55,.11,.18],[0,.97,1.34],'#1c2a3c');
  addBox([1.1,.1,.25],[0,1.78,.42],'#2865bd');
  addBox([.23,.14,.28],[0,1.91,.42],'#aab8c8');
  addCylinder(.12,.22,[0,1.95,-.43],'#aab8c8',[0,0,Math.PI/2]);
  addSphere(.095,[0,1.95,-.55],'#263b55');
  for (const x of [-.76,.76]) {
    addBox([.38,.14,.06],[x,.78,-1.56],'#eaf6ff');
    addBox([.31,.11,.045],[x,.79,1.56],'#c43b4a');
  }
  addBox([1.75,.12,.12],[0,.5,-1.56],'#aab8c8');
  addBox([1.75,.12,.12],[0,.5,1.56],'#1c2a3c');

  const wheels = [];
  for (const x of [-1.12,1.12]) {
    for (const z of [-1.0,1.0]) {
      wheels.push({ x, z });
    }
  }

  let robotState = { command: 'STOP', camera_active: false, emergency_stop: false };
  let position = [0, 0, 0];
  let yaw = 0;
  let wheelSpin = 0;
  let lastTime = performance.now();
  let animationFrameId = null;
  let azimuth = 0.72;
  let elevation = 0.49;
  let distance = 9.2;
  let dragging = false;
  let pointerX = 0;
  let pointerY = 0;
  const target = [0, .72, 0];

  canvas.addEventListener('pointerdown', (event) => {
    dragging = true; pointerX = event.clientX; pointerY = event.clientY;
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', (event) => {
    if (!dragging) return;
    const dx = event.clientX - pointerX, dy = event.clientY - pointerY;
    pointerX = event.clientX; pointerY = event.clientY;
    azimuth -= dx * .008;
    elevation = Math.max(.12, Math.min(1.25, elevation + dy * .006));
  });
  const releasePointer = () => { dragging = false; };
  canvas.addEventListener('pointerup', releasePointer);
  canvas.addEventListener('pointercancel', releasePointer);
  canvas.addEventListener('wheel', (event) => {
    event.preventDefault();
    distance = Math.max(5.2, Math.min(17, distance + event.deltaY * .008));
  }, { passive: false });

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(container.clientWidth * dpr));
    const height = Math.max(1, Math.round(container.clientHeight * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width; canvas.height = height;
    }
    gl.viewport(0, 0, width, height);
  }
  if (window.ResizeObserver) new ResizeObserver(resize).observe(container);
  else window.addEventListener('resize', resize);
  resize();

  function draw(geo, model, color, viewProjection) {
    const mvp = multiply(viewProjection, model);
    gl.bindBuffer(gl.ARRAY_BUFFER, geo.positionBuffer);
    gl.enableVertexAttribArray(locations.position);
    gl.vertexAttribPointer(locations.position, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, geo.normalBuffer);
    gl.enableVertexAttribArray(locations.normal);
    gl.vertexAttribPointer(locations.normal, 3, gl.FLOAT, false, 0, 0);
    gl.uniformMatrix4fv(locations.mvp, false, mvp);
    gl.uniformMatrix4fv(locations.model, false, model);
    gl.uniform3fv(locations.color, color);
    gl.drawArrays(geo.mode, 0, geo.count);
  }

  function animate(now) {
    animationFrameId = null;
    if (document.visibilityState === 'hidden') return;
    const dt = Math.min(.05, Math.max(0, (now - lastTime) / 1000));
    lastTime = now;
    const command = robotState.emergency_stop || !robotState.camera_active ? 'STOP' : (robotState.command || 'STOP');
    const direction = command === 'FORWARD' ? 1 : command === 'BACKWARD' ? -1 : 0;
    const turn = command === 'TURN LEFT' ? 1 : command === 'TURN RIGHT' ? -1 : 0;
    if (turn) {
      // Positive yaw is a LEFT turn for this model (its nose points along -Z).
      yaw += turn * 1.22 * dt;
      // Keep yaw bounded so long sessions do not accumulate huge angles.
      yaw = motionMath.normalizeAngle(yaw);
    }
    if (direction) {
      // Rotate the model's local forward vector (0, 0, -1) by the same Yaw
      // matrix used for the chassis. This keeps translation aligned with the
      // direction the nose is actually pointing after either turn command.
      const distanceStep = 1.2 * dt;
      position = motionMath.move(position, yaw, direction, distanceStep);
      wheelSpin += direction * 1.2 * dt / .43;
      position[0] = Math.max(-22, Math.min(22, position[0]));
      position[2] = Math.max(-22, Math.min(22, position[2]));
    }

    resize();
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.clearColor(.96, .975, .99, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(program);

    const aspect = canvas.width / Math.max(1, canvas.height);
    const projection = perspective(37 * Math.PI / 180, aspect, .1, 140);
    const eye = [
      position[0] + Math.sin(azimuth) * Math.cos(elevation) * distance,
      Math.sin(elevation) * distance + .15,
      position[2] + Math.cos(azimuth) * Math.cos(elevation) * distance,
    ];
    target[0] += (position[0] - target[0]) * .035;
    target[2] += (position[2] - target[2]) * .035;
    const view = lookAt(eye, target, [0, 1, 0]);
    const vp = multiply(projection, view);

    // Ground plate and grid drawn as a fine set of local ground-plane lines.
    draw(meshes[0].geo, meshes[0].local, meshes[0].color, vp);
    draw(gridGeo, identity(), hexColor('#dbe4ef'), vp);

    // Soft, flattened floor shadow under the chassis.
    const shadowModel = multiply(translation(position[0], .006, position[2]), multiply(rotateY(yaw), scaling(1.55, .006, 2.0)));
    draw(box, shadowModel, hexColor('#d7e0eb'), vp);

    const root = multiply(translation(position[0], 0, position[2]), rotateY(yaw));
    for (const mesh of meshes.slice(1)) {
      draw(mesh.geo, multiply(root, mesh.local), mesh.color, vp);
    }
    for (const wheel of wheels) {
      const wheelRoot = multiply(root, multiply(translation(wheel.x, .43, wheel.z), multiply(rotateX(wheelSpin), rotateZ(Math.PI / 2))));
      draw(cylinder, multiply(wheelRoot, scaling(.43, .14, .43)), hexColor('#202936'), vp);
      draw(cylinder, multiply(wheelRoot, scaling(.245, .148, .245)), hexColor('#aab8c8'), vp);
      draw(cylinder, multiply(wheelRoot, scaling(.09, .155, .09)), hexColor('#6d9fe5'), vp);
    }
    animationFrameId = requestAnimationFrame(animate);
  }

  function scheduleFrame() {
    if (animationFrameId === null && document.visibilityState !== 'hidden') {
      animationFrameId = requestAnimationFrame(animate);
    }
  }
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') {
      if (animationFrameId !== null) cancelAnimationFrame(animationFrameId);
      animationFrameId = null;
    } else {
      lastTime = performance.now();
      scheduleFrame();
    }
  });
  window.addEventListener('pagehide', () => {
    if (animationFrameId !== null) cancelAnimationFrame(animationFrameId);
    animationFrameId = null;
  }, { once: true });
  window.addEventListener('pageshow', () => {
    lastTime = performance.now();
    scheduleFrame();
  });

  scheduleFrame();
  if (loading) loading.classList.add('hidden');
  window.robot3D = {
    setState(state) { robotState = { ...robotState, ...(state || {}) }; },
    reset() { position = [0, 0, 0]; yaw = 0; wheelSpin = 0; target[0] = 0; target[2] = 0; },
  };
})();
