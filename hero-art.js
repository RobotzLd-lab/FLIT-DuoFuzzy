// A quiet, fixed network behind the masthead. Only the nearby edges respond to the pointer.
(() => {
  const canvas = document.querySelector('#fl-network');
  const hero = canvas.parentElement;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let width = 0, height = 0, frame = 0, cursor = null;
  let nodes = [], edges = [];
  function draw() {
    frame = 0;
    ctx.clearRect(0, 0, width, height);
    for (const [a, b] of edges) {
      const warmth = a.warm && b.warm;
      const distance = cursor ? Math.hypot((a.x + b.x) / 2 - cursor.x, (a.y + b.y) / 2 - cursor.y) : Infinity;
      const alpha = (a.ink + b.ink) / 2 + .2 * Math.max(0, 1 - distance / 145);
      ctx.strokeStyle = 'rgba(' + (warmth ? '246,164,119,' : '156,178,232,') + alpha + ')';
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    for (const node of nodes) {
      ctx.beginPath(); ctx.arc(node.x, node.y, node.size, 0, 2 * Math.PI);
      ctx.fillStyle = 'rgba(' + (node.warm ? '255,174,125,' : '178,194,240,') + Math.min(.65, node.ink * 2.3) + ')';
      ctx.fill();
    }
  }
  function schedule() { if (!frame) frame = requestAnimationFrame(draw); }
  function resize() {
    const box = canvas.getBoundingClientRect(), scale = Math.min(devicePixelRatio || 1, 1.5);
    width = box.width; height = box.height;
    if (!width || !height) return;
    canvas.width = Math.round(width * scale); canvas.height = Math.round(height * scale);
    ctx.setTransform(scale, 0, 0, scale, 0, 0); ctx.lineWidth = .85;
    const cols = Math.min(38, Math.ceil(width / 104)) + 2;
    const rows = Math.ceil(height / 82) + 2;
    let seed = 7721;
    const next = () => { seed = (Math.imul(seed,1664525) + 1013904223) >>> 0; return seed / 4294967296; };
    nodes = []; edges = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const x = (c - .64 + (r % 2) * .42 + next() * .48) * width / (cols - 2);
        const y = (r - .68 + next() * .58) * height / (rows - 2);
        const rim = Math.min(1, Math.hypot((x / width - .42) * 1.4, (y / height - .48) * 1.6));
        const node = {x,y,ink:.018 + .185 * rim * rim,size:1 + next() * 1.45,warm:x > width * .54};
        const i = nodes.length;
        if (c && next() > .21) edges.push([nodes[i - 1], node]);
        if (r && next() > .24) edges.push([nodes[i - cols], node]);
        if (r && c && next() > .38) edges.push([nodes[i - cols - 1], node]);
        nodes.push(node);
      }
    }
    schedule();
  }
  hero.addEventListener('pointermove', e => {
    if (e.pointerType !== 'mouse' || reduced.matches) return;
    const rect = canvas.getBoundingClientRect();
    cursor = {x:e.clientX - rect.left, y:e.clientY - rect.top}; schedule();
  }, {passive:true});
  hero.addEventListener('pointerleave', () => { cursor = null; schedule(); });
  new ResizeObserver(resize).observe(canvas);
})();
