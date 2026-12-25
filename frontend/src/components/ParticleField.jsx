import React, { useEffect, useRef } from "react";

const PARTICLE_COUNT = 32;
const MAX_DIST = 120;
const MAX_DIST_SQ = MAX_DIST * MAX_DIST;

function randomBetween(a, b) {
  return a + Math.random() * (b - a);
}

/**
 * 60 FPS ParticleField
 * - Zero per-frame radial gradient allocations (uses soft pre-baked fill opacity)
 * - Squared distance check (avoids Math.sqrt in inner loop)
 * - Automatically pauses when tab is hidden
 * - Respects user prefers-reduced-motion setting
 */
export default function ParticleField() {
  const canvasRef = useRef(null);
  const particles = useRef([]);
  const raf = useRef(null);

  useEffect(() => {
    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) return;

    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { alpha: true });
    if (!ctx) return;

    let paused = false;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);

    const resize = () => {
      const w = window.innerWidth;
      const h = window.innerHeight;
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();

    const COLORS = [
      "rgba(139,92,246,",
      "rgba(6,182,212,",
      "rgba(16,185,129,",
    ];

    particles.current = Array.from({ length: PARTICLE_COUNT }, () => ({
      x: Math.random() * window.innerWidth,
      y: Math.random() * window.innerHeight,
      r: randomBetween(1.1, 2.4),
      vx: randomBetween(-0.18, 0.18),
      vy: randomBetween(-0.22, -0.05),
      color: COLORS[Math.floor(Math.random() * COLORS.length)],
      alpha: randomBetween(0.22, 0.55),
      life: Math.random(),
    }));

    const draw = () => {
      if (paused) return;
      const w = window.innerWidth;
      const h = window.innerHeight;
      ctx.clearRect(0, 0, w, h);

      const list = particles.current;
      for (let i = 0; i < list.length; i++) {
        const p = list[i];
        p.x += p.vx;
        p.y += p.vy;
        p.life = (p.life + 0.0022) % 1;
        const opacity = Math.sin(p.life * Math.PI) * p.alpha;

        if (p.y < -8) p.y = h + 8;
        if (p.x < -8) p.x = w + 8;
        if (p.x > w + 8) p.x = -8;

        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = `${p.color}${opacity.toFixed(2)})`;
        ctx.fill();
      }

      ctx.lineWidth = 0.6;
      for (let i = 0; i < list.length; i++) {
        const a = list[i];
        for (let j = i + 1; j < list.length; j++) {
          const b = list[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const distSq = dx * dx + dy * dy;
          if (distSq < MAX_DIST_SQ) {
            const alpha = (1 - distSq / MAX_DIST_SQ) * 0.08;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.strokeStyle = `rgba(34,211,238,${alpha.toFixed(3)})`;
            ctx.stroke();
          }
        }
      }

      raf.current = requestAnimationFrame(draw);
    };

    const onVis = () => {
      if (document.hidden) {
        paused = true;
        if (raf.current) cancelAnimationFrame(raf.current);
      } else {
        paused = false;
        raf.current = requestAnimationFrame(draw);
      }
    };

    window.addEventListener("resize", resize, { passive: true });
    document.addEventListener("visibilitychange", onVis);
    raf.current = requestAnimationFrame(draw);

    return () => {
      paused = true;
      if (raf.current) cancelAnimationFrame(raf.current);
      window.removeEventListener("resize", resize);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="fixed inset-0 z-0 pointer-events-none"
      style={{ opacity: 0.72, willChange: "transform" }}
    />
  );
}
