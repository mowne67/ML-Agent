// An illustrative response surface. The notebook below uses measured run data.
(() => {
  const canvas = document.querySelector('#surface');
  const context = canvas.getContext('2d');
  if (!context) return;
  const size = 84;
  const peak = (x, y, cx, cy, sx, sy) =>
    Math.exp(-((x - cx) ** 2 / sx + (y - cy) ** 2 / sy));
  const heightAt = (x, y) => .025
    + 1.04 * peak(x, y, .14, -.21, .13, .32)
    + .54 * peak(x, y, -.53, .24, .10, .25)
    + .43 * peak(x, y, .64, .50, .14, .12)
    + .065 * (1 + Math.sin(x * 4 + y * 3)) * peak(x, y, 0, 0, 1, 1);
  const vertices = Array.from({length:size+1}, (_, i) =>
    Array.from({length:size+1}, (_, j) => {
      const x = 2*i/size - 1, y = 2*j/size - 1;
      return {x, y, z:heightAt(x,y)};
    }));
  const locations = [[-.53, .24], [.14, -.21], [.64, .50], [.22, -.32], [.52, .28], [-.42, .08]];
  const blue = getComputedStyle(canvas).getPropertyValue('--blue').trim();
  let selection = null;
  let angle = .58;
  function draw() {
    const scale = Math.max(1, Math.min(2.5, devicePixelRatio * canvas.clientWidth / 620));
    canvas.width = Math.round(620 * scale);
    canvas.height = Math.round(370 * scale);
    context.setTransform(scale, 0, 0, scale, 0, 0);
    const cos = Math.cos(angle), sin = Math.sin(angle);
    function project(x,y,z=0) {
      return [310 + (x*cos-y*sin)*191, 242 + (x*sin+y*cos)*67-z*168];
    }
    function line(points, color, width=1) {
      context.beginPath();
      points.forEach(([x,y], i) => i ? context.lineTo(x,y) : context.moveTo(x,y));
      context.strokeStyle=color; context.lineWidth=width; context.stroke();
    }
    function label(value,x,y,color='#687480') {
      context.fillStyle=color; context.font='10px ui-monospace, monospace';
      context.fillText(value,x,y);
    }
    for (let n=-1.1;n<1.11;n+=.11) {
      line([project(-1.12,n),project(1.12,n)],'#cad2dd',.7);
      line([project(n,-1.12),project(n,1.12)],'#cad2dd',.7);
    }
    // Paint the mesh from the rear edge so the peaks occlude the far slopes.
    const points = vertices.map(row => row.map(({x,y,z}) => project(x,y,z)));
    const ascendingX = sin >= 0, ascendingY = cos >= 0;
    for (let a=0;a<size;a++) {
      const i = ascendingX ? a : size-1-a;
      for (let b=0;b<size;b++) {
        const j = ascendingY ? b : size-1-b;
        const v = vertices[i][j];
        const slope = (vertices[i+1][j].z-v.z)*size/2;
        const lightness = Math.max(39,Math.min(91,83 - v.z*29 - slope*10));
        const fill = 'hsl('+ (229 + v.z*7) +' 82% '+lightness+'%)';
        const face = [points[i][j],points[i+1][j],points[i+1][j+1],points[i][j+1]];
        context.beginPath(); face.forEach(([x,y],k) => k ? context.lineTo(x,y) : context.moveTo(x,y));
        context.closePath();context.fillStyle=fill;context.fill();
        context.strokeStyle=fill;context.lineWidth=.65;context.stroke();
        line([face[0],face[1]],'rgba(37,58,171,.69)',.54);
        line([face[0],face[3]],'rgba(52,75,199,.54)',.5);
      }
    }
    const [ax,ay] = project(0,1.2), [bx,by] = project(1.2,0);
    label('θ₁',ax-6,ay+12); label('θ₂',bx+3,by+12);
    if (!selection) return;
    const [x,y] = locations[selection.index];
    const [px,py] = project(x,y,heightAt(x,y));
    context.font = '11px ui-monospace, monospace';
    const width = context.measureText(selection.label).width + 18;
    const lx = Math.max(6, Math.min(614 - width, px + 22));
    const ly = Math.max(10, py - 38);
    line([[px,py], [lx+6,ly+19]], blue, 1.5);
    context.fillStyle = blue;
    context.fillRect(lx,ly,width,20);
    context.fillStyle = '#fff';
    context.fillText(selection.label,lx+9,ly+14);
    context.beginPath();
    context.arc(px,py,5,0,Math.PI*2);
    context.fillStyle = blue;
    context.fill();
    context.lineWidth = 2;
    context.strokeStyle = '#fff';
    context.stroke();
  }
  document.addEventListener('experiment-selected', event => {
    selection = event.detail;
    canvas.setAttribute('aria-label', selection
      ? 'Illustrative search space. Selected experiment: ' + selection.label
      : 'Illustrative model search space awaiting the first experiment.');
    draw();
  });
  document.querySelector('#rotate-view').addEventListener('click',() => {angle += Math.PI/6; draw()});
  let lastWidth = 0;
  new ResizeObserver(() => {
    if (canvas.clientWidth !== lastWidth) {lastWidth=canvas.clientWidth;draw()}
  }).observe(canvas);
  draw();
})();
