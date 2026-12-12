/**
 * Lesson 5: a small 3D scatter plot in SVG (no 3D library). Drag to rotate; it turns slowly on its
 * own until touched (not with prefers-reduced-motion). Points are depth-sorted and fade with depth.
 */
import { useEffect, useMemo, useRef, useState } from 'react';

export interface Ponto3D {
  id: string | number;
  p: [number, number, number];
  cor: string;
  rotulo?: string;
  /** Bigger and labelled (e.g. the question). */
  destaque?: boolean;
  /** Draw a line from this point to the highlighted one (e.g. the retrieved chunks). */
  ligar?: boolean;
  titulo?: string;
}

export default function Embedding3D({ pontos, altura = 360, rotulos = true, eixos = ['CP1', 'CP2', 'CP3'] }: {
  pontos: Ponto3D[];
  altura?: number;
  rotulos?: boolean;
  eixos?: [string, string, string] | string[];
}) {
  const [ang, setAng] = useState({ yaw: 0.6, pitch: -0.35 });
  const [auto, setAuto] = useState(() => typeof window !== 'undefined' && !window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const drag = useRef<{ x: number; y: number; yaw: number; pitch: number } | null>(null);

  useEffect(() => {
    if (!auto) return;
    let raf = 0;
    let last = performance.now();
    const tick = (t: number) => {
      const dt = Math.min(64, t - last);
      last = t;
      setAng((a) => ({ ...a, yaw: a.yaw + dt * 0.00025 }));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [auto]);

  // Center and scale the cloud to the unit cube.
  const norm = useMemo(() => {
    if (!pontos.length) return [] as [number, number, number][];
    const c = [0, 1, 2].map((k) => pontos.reduce((s, p) => s + p.p[k], 0) / pontos.length);
    const r = Math.max(1e-9, ...pontos.map((p) => Math.hypot(p.p[0] - c[0], p.p[1] - c[1], p.p[2] - c[2])));
    return pontos.map((p) => [0, 1, 2].map((k) => (p.p[k] - c[k]) / r) as [number, number, number]);
  }, [pontos]);

  const W = 640;
  const H = altura;
  const S = Math.min(W, H) * 0.42;
  const proj = (v: [number, number, number]) => {
    const { yaw, pitch } = ang;
    const x1 = v[0] * Math.cos(yaw) - v[2] * Math.sin(yaw);
    const z1 = v[0] * Math.sin(yaw) + v[2] * Math.cos(yaw);
    const y2 = v[1] * Math.cos(pitch) - z1 * Math.sin(pitch);
    const z2 = v[1] * Math.sin(pitch) + z1 * Math.cos(pitch);
    const f = 3 / (3 + z2);
    return { x: W / 2 + x1 * S * f, y: H / 2 - y2 * S * f, z: z2, f };
  };

  const alvo = pontos.findIndex((p) => p.destaque);
  const pa = alvo >= 0 ? proj(norm[alvo]) : null;
  const ordem = pontos.map((_, i) => i).sort((a, b) => proj(norm[b]).z - proj(norm[a]).z);
  const eixo = (k: number) => {
    const e: [number, number, number] = [0, 0, 0];
    e[k] = 1.15;
    const a = proj([0, 0, 0]);
    const b = proj(e);
    return { a, b };
  };

  const down = (e: React.PointerEvent) => {
    (e.target as Element).setPointerCapture?.(e.pointerId);
    drag.current = { x: e.clientX, y: e.clientY, ...ang };
    setAuto(false);
  };
  const move = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    setAng({ yaw: d.yaw + (e.clientX - d.x) * 0.01, pitch: Math.max(-1.4, Math.min(1.4, d.pitch + (e.clientY - d.y) * 0.01)) });
  };
  const up = () => { drag.current = null; };
  const key = (e: React.KeyboardEvent) => {
    const step = 0.12;
    if (e.key === 'ArrowLeft') setAng((a) => ({ ...a, yaw: a.yaw - step }));
    else if (e.key === 'ArrowRight') setAng((a) => ({ ...a, yaw: a.yaw + step }));
    else if (e.key === 'ArrowUp') setAng((a) => ({ ...a, pitch: Math.max(-1.4, a.pitch - step) }));
    else if (e.key === 'ArrowDown') setAng((a) => ({ ...a, pitch: Math.min(1.4, a.pitch + step) }));
    else return;
    e.preventDefault();
    setAuto(false);
  };

  return (
    <svg className="e3d" viewBox={`0 0 ${W} ${H}`} role="img" tabIndex={0}
      aria-label="Gráfico 3D dos vetores. Arraste ou use as setas para girar."
      onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up} onKeyDown={key}>
      {[0, 1, 2].map((k) => {
        const { a, b } = eixo(k);
        return (
          <g key={k}>
            <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="var(--steel-600)" strokeWidth={1.5} strokeDasharray="4 4" />
            <text x={b.x} y={b.y} fill="var(--steel-400)" fontSize={11} textAnchor="middle">{eixos[k]}</text>
          </g>
        );
      })}
      {pa && ordem.map((i) => {
        if (!pontos[i].ligar) return null;
        const q = proj(norm[i]);
        return <line key={`l${i}`} x1={pa.x} y1={pa.y} x2={q.x} y2={q.y} stroke="var(--gold-400)" strokeOpacity={0.55} strokeWidth={1.5} />;
      })}
      {ordem.map((i) => {
        const pt = pontos[i];
        const q = proj(norm[i]);
        const r = (pt.destaque ? 9 : pt.ligar ? 7 : 5) * q.f;
        const op = 0.45 + 0.55 * Math.max(0, Math.min(1, (1.2 - q.z) / 2.4));
        return (
          <g key={pt.id} opacity={op}>
            <circle cx={q.x} cy={q.y} r={r} fill={pt.cor} stroke={pt.destaque ? '#fff' : 'var(--navy-900)'} strokeWidth={pt.destaque ? 2 : 1}>
              {pt.titulo && <title>{pt.titulo}</title>}
            </circle>
            {rotulos && pt.rotulo && (
              <text x={q.x + r + 4} y={q.y + 4} fill={pt.destaque ? '#fff' : 'var(--steel-200)'} fontSize={pt.destaque ? 13 : 11} fontWeight={pt.destaque ? 700 : 400}>
                {pt.rotulo}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}
