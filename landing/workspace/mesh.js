// A stylized search surface. Each marker corresponds to a cross-validation score
// in the recorded run below. Draw once at high resolution, then scale with CSS.
function drawSurface(canvas) {
  const ctx = canvas.getContext("2d");
  ctx.scale(2, 2);
  let seed = 9121;
  function random() {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  }
  const { sin, cos, exp, PI } = Math;
  function terrain(x, z) {
    const u = x + 24 * sin(z * 10 + x / 130) + 12 * sin(z * 28 + x / 63);
    const hill = (cx, cz, w, d) => exp(-(((u - cx) / w) ** 2 + ((z - cz) / d) ** 2));
    return (
      326 +
      z * 318 -
      hill(671, 0.375, 132, 0.207) * 262 -
      hill(405, 0.5, 117, 0.178) * 148 -
      hill(886, 0.64, 99, 0.155) * 133 -
      hill(1060, 0.19, 166, 0.23) * 104 -
      hill(605, 0.85, 270, 0.155) * 95 -
      hill(214, 0.81, 145, 0.18) * 81 +
      23 * sin(z * 13 + x / 86) +
      10 * sin(z * 26 - x / 53) +
      4 * cos(z * 32 + x / 23)
    );
  }
  function glow(x, y, r, color) {
    const g = ctx.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, color);
    g.addColorStop(1, "transparent");
    ctx.fillStyle = g;
    ctx.fillRect(x - r, y - r, 2 * r, 2 * r);
  }
  glow(684, 255, 360, "#124eed66");
  glow(482, 351, 320, "#3e35ff4a");
  glow(927, 390, 330, "#244dff42");
  for (let i = 0; i < 2050; i++) {
    const x = random() * 1060,
      y = 80 + random() * 500;
    ctx.fillStyle = "rgba(118,176,255," + random() ** 3 * 0.82 + ")";
    ctx.fillRect(x, y, random() * 2, random() * 2);
  }

  // Draw distant rows first, masking the points hidden by nearer slopes.
  const columns = 360;
  const rows = 156;
  const previous = [];
  const tracks = [];
  for (let j = 0; j <= rows; j++) {
    const z = j / rows;
    const row = [];
    ctx.beginPath();
    for (let i = 0; i <= columns; i++) {
      const x = (i / columns - 0.5) * (1090 + 620 * z) + 530 + 88 * z + 21 * sin(z * 9 + i * 0.035);
      const y = terrain(x, z);
      row.push({ x, y });
      ctx.lineTo(x, y);
    }
    ctx.lineTo(1100, 750);
    ctx.lineTo(-10, 750);
    ctx.fillStyle = "#04081a99";
    ctx.fill();
    ctx.beginPath();
    for (const { x, y } of row) ctx.lineTo(x, y);
    ctx.lineWidth = j % 5 ? 0.48 : 0.88;
    ctx.strokeStyle = j % 5 ? "#537aff68" : "#6897ff9e";
    ctx.stroke();
    for (let i = 0; i < columns; i++) {
      const { x, y } = row[i];
      if (x < 0 || x > 1060) continue;
      if (j && i % 2 === 0) {
        ctx.beginPath();
        ctx.moveTo(previous[i].x, previous[i].y);
        ctx.lineTo(x, y);
        ctx.strokeStyle = "#446cff69";
        ctx.lineWidth = 0.65;
        ctx.stroke();
      }
      const slope = (row[i + 1].y - y) / (row[i + 1].x - x);
      const light = Math.max(
        0,
        Math.min(1, 0.4 - 0.31 * slope + 0.32 * cos(z * 23 + x / 101) + 0.25 * random()),
      );
      const radius = (0.44 + 0.54 * z + 0.5 * light) * (0.5 + random() * 0.92);
      ctx.fillStyle =
        "hsl(" + (247 - light * 39 + 12 * sin(x / 98 + z * 7)) + " 100% " + (51 + light * 30) + "%)";
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, PI * 2);
      ctx.fill();
      if (random() < 0.19) {
        ctx.fillStyle = "#8ab9ff99";
        ctx.fillRect(x + random() * 6, y - random() ** 3 * 42, 1.15, 1.15);
      }
    }
    // Save projected paths for the moving lights without repainting the terrain.
    if (j >= 50 && j % 6 === 0) tracks.push(row);
    previous.splice(0, previous.length, ...row);
  }

  // Find the visible crests so their lights and labels follow the geometry.
  ctx.globalCompositeOperation = "lighter";
  const peaks = [];
  for (const [name, left, right] of [
    ["best", 570, 770],
    ["second", 320, 482],
    ["third", 810, 935],
  ]) {
    let x,
      y = Infinity;
    for (let i = left; i < right; i++) {
      for (let j = name === "third" ? 80 : 0; j < rows; j++) {
        const height = terrain(i, j / rows);
        if (height < y) {
          x = i;
          y = height;
        }
      }
    }
    const marker = document.querySelector("." + name);
    marker.style.left = x / 10.6 + "%";
    marker.style.top = y / 6.9 + "%";
    peaks.push({ x, y });
    glow(x, y, 130, "#084bffa0");
    glow(x, y, 42, "#207cff");
    glow(x, y, 13, "#6ccfff");
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.filter = "blur(9px)";
  ctx.globalAlpha = 0.65;
  ctx.drawImage(canvas, 0, 0);
  return { tracks, peaks };
}

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

function animateLandscape({ tracks, peaks }) {
  const canvas = document.querySelector(".lights");
  const ctx = canvas.getContext("2d");
  const control = document.querySelector(".motion");
  const motes = Array.from({ length: 110 }, () => ({
    x: 220 + Math.random() * 840,
    y: 130 + Math.random() * 400,
    phase: Math.random(),
    duration: 4 + Math.random() * 6,
  }));

  // Reuse one soft light rather than computing a gradient for each particle.
  const sprite = document.createElement("canvas");
  sprite.width = sprite.height = 64;
  const brush = sprite.getContext("2d");
  const halo = brush.createRadialGradient(32, 32, 0, 32, 32, 32);
  halo.addColorStop(0, "#fff");
  halo.addColorStop(0.12, "#9eeaff");
  halo.addColorStop(0.38, "#378aff80");
  halo.addColorStop(1, "#154fff00");
  brush.fillStyle = halo;
  brush.fillRect(0, 0, 64, 64);
  function light(x, y, radius, opacity) {
    ctx.globalAlpha = opacity;
    ctx.drawImage(sprite, x - radius, y - radius, radius * 2, radius * 2);
  }

  function paint(time) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.globalCompositeOperation = "lighter";
    for (const mote of motes) {
      const t = (time / mote.duration + mote.phase) % 1;
      light(mote.x + 14 * Math.sin(4 * t), mote.y - t * 76, 4, Math.sin(t * Math.PI) ** 2);
    }

    // Interpolate along the same paths as the dots in the still surface.
    tracks.forEach((row, i) => {
      const t = (time / (7 + (i % 5)) + i * 0.618) % 1;
      const position = 62 + t * 243;
      for (let j = 0; j < 28; j++) {
        const u = position - j * 0.56;
        const index = Math.floor(u);
        const a = row[index],
          b = row[index + 1];
        const x = a.x + (b.x - a.x) * (u - index);
        if (x < 0 || x > 1060) continue;
        const y = a.y + (b.y - a.y) * (u - index);
        light(x, y, j === 0 ? 15 : 7, (1 - j / 28) ** 2 * 0.85);
      }
    });
    peaks.forEach(({ x, y }, i) => {
      const t = (time / 4.2 + i / 3) % 1;
      light(x, y, 95, 0.42 * (1 + Math.cos(t * Math.PI * 2)));
      ctx.globalAlpha = (1 - t) ** 3;
      ctx.strokeStyle = "#a3daff";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.arc(x, y, 10 + 80 * t, 0, Math.PI * 2);
      ctx.stroke();
    });
  }

  let visible = false,
    paused = false,
    frame,
    last,
    elapsed = 0;
  function tick(now) {
    if (now - last >= 1000 / 30 - 1) {
      elapsed += Math.min(now - last, 100);
      last = now;
      paint(elapsed / 1000);
    }
    frame = requestAnimationFrame(tick);
  }
  function sync() {
    cancelAnimationFrame(frame);
    control.hidden = reducedMotion.matches;
    canvas.hidden = reducedMotion.matches;
    if (paused || !visible || document.hidden || reducedMotion.matches) return;
    last = performance.now();
    frame = requestAnimationFrame(tick);
  }
  control.addEventListener("click", () => {
    paused = !paused;
    control.classList.toggle("paused", paused);
    control.setAttribute("aria-label", (paused ? "Play" : "Pause") + " landscape animation");
    sync();
  });
  reducedMotion.addEventListener("change", sync);
  document.addEventListener("visibilitychange", sync);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  }).observe(canvas.parentElement);
}

const decisions = [
  [
    "Establish a baseline",
    "MLAgent started with gradient boosting at its default settings. The first score gave the AI a reference for every change that followed.",
  ],
  [
    "Try shallower trees",
    "The AI limited tree depth to six to reduce overfitting. The average score rose from 0.9672 to 0.9703.",
  ],
  [
    "Test a longer training run",
    "The AI kept the depth limit and doubled the boosting rounds to 200. The score fell to 0.9684, below the previous result.",
  ],
  [
    "Switch to a linear model",
    "More boosting rounds lowered the score. The AI tried logistic regression with scaled inputs and got the highest score of the run.",
  ],
];
const trials = document.querySelectorAll(".results button");
const points = document.querySelectorAll(".plot circle");
trials.forEach((trial, index) =>
  trial.addEventListener("click", () => {
    if (trial.getAttribute("aria-pressed") === "true") return;
    trials.forEach((button, i) => {
      button.setAttribute("aria-pressed", i === index);
      points[i].classList.toggle("active", i === index);
      points[i].setAttribute("r", i === index ? 6 : 4);
    });
    document.querySelector(".decision h3 span").textContent = decisions[index][0];
    document.querySelector(".decision p").textContent = decisions[index][1];
    if (!reducedMotion.matches) {
      const explanation = document.querySelector(".decision [aria-live]");
      explanation.getAnimations().forEach((animation) => animation.cancel());
      explanation.animate(
        [
          { opacity: 0.3, transform: "translateY(6px)" },
          { opacity: 1, transform: "none" },
        ],
        { duration: 260, easing: "ease-out" },
      );
    }
  }),
);

document.querySelectorAll(".peak").forEach((marker) => {
  marker.addEventListener("click", () => {
    const trial = trials[Number(marker.dataset.trial)];
    trial.click();
    trial.focus({ preventScroll: true });
  });
});

const toggle = document.querySelector(".toggle");
const nav = document.querySelector("nav");
function menu(open) {
  nav.classList.toggle("open", open);
  toggle.setAttribute("aria-expanded", open);
}
toggle.addEventListener("click", () => {
  menu(!nav.classList.contains("open"));
  if (nav.classList.contains("open")) nav.querySelector("a").focus();
});
document.addEventListener("click", (event) => {
  if (!toggle.contains(event.target)) menu(false);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && nav.classList.contains("open")) {
    menu(false);
    toggle.focus();
  }
});

const copy = document.querySelector(".command button");
copy.addEventListener("click", async () => {
  const code = document.querySelector(".command code");
  try {
    await navigator.clipboard.writeText(code.textContent);
    copy.textContent = "Copied";
  } catch {
    window.getSelection().selectAllChildren(code);
    copy.textContent = "Selected";
  }
  setTimeout(() => {
    copy.textContent = "Copy";
  }, 2000);
});

const reveal = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      entry.target.classList.add("in-view");
      reveal.unobserve(entry.target);
    }
  },
  { threshold: 0.12 },
);
document.querySelectorAll(".plot, .steps, .split, .title").forEach((section) => reveal.observe(section));

animateLandscape(drawSurface(document.querySelector("canvas")));
