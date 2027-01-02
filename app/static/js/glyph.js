// One visual sentence used everywhere: the ring is what the model expected, the disc is what was recorded, colour is the difference.
import { s } from "./dom.js";

export const C = {
  ink: "#16212b", soft: "#55636f", faint: "#8a97a2", line: "#dbe1e6", surface: "#ffffff",
  match: "#8b959e", matchSoft: "#c3cad0", ring: "#2a3642",
  over: "#df5a0c", overTint: "#f9d9c4", overPale: "#ecc0a4", overFaint: "#f9ece3",
  under: "#0f62c4", underPale: "#a9c7ec",
};

// Circles from back to front. e and r are movements per hour; area is proportional to them.
export function circles(e, r, scale, clear) {
  const ring = scale * Math.sqrt(Math.max(0, e)), disc = scale * Math.sqrt(Math.max(0, r));
  if (r <= e) {
    return [
      { r: ring, fill: clear ? C.overTint : C.overFaint, stroke: clear ? C.over : C.overPale, width: clear ? 2 : 1 },
      { r: Math.min(disc, ring), fill: C.match },
    ];
  }
  return [
    { r: disc, fill: clear ? C.under : C.underPale },
    { r: ring, fill: C.match, stroke: C.surface, width: 1 },
  ];
}

export function paint(ctx, x, y, list) {
  for (const c of list) {
    if (c.r < 0.4) continue;
    ctx.beginPath();
    ctx.arc(x, y, c.r, 0, 2 * Math.PI);
    ctx.fillStyle = c.fill;
    ctx.fill();
    if (c.stroke && c.r > 2) {
      ctx.lineWidth = c.width;
      ctx.strokeStyle = c.stroke;
      ctx.stroke();
    }
  }
}

export function glyph(e, r, scale, clear, size, props = {}) {
  return s("svg", { width: size, height: size, viewBox: `${-size / 2} ${-size / 2} ${size} ${size}`, "aria-hidden": "true", ...props },
    circles(e, r, scale, clear).filter((c) => c.r > 0.3).map((c) => s("circle", { r: c.r.toFixed(2), fill: c.fill, stroke: c.stroke, "stroke-width": c.width })));
}

// A small icon that always fits its box: shows the proportion of expected to recorded, not the absolute volume.
export function icon(e, r, clear, size = 26) {
  return glyph(e, r, (size / 2 - 1.5) / Math.sqrt(Math.max(e, r, 1e-6)), clear, size);
}
