import type { ButtonHTMLAttributes, ReactNode } from "react";
import { cn } from "../utils/cn";

export function Card({ title, right, children, className }: { title?: ReactNode; right?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cn("rounded-2xl border border-ink-600/70 bg-ink-800/80 p-4 shadow-lg shadow-black/20 backdrop-blur", className)}>
      {(title || right) && (
        <header className="mb-3 flex items-center justify-between gap-2">
          <h3 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-parch-500">{title}</h3>
          {right}
        </header>
      )}
      {children}
    </section>
  );
}

export function Btn({ variant = "ghost", className, ...p }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "ghost" | "danger" }) {
  return (
    <button
      {...p}
      className={cn(
        "inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-2 text-sm font-medium transition active:scale-[.97] disabled:pointer-events-none disabled:opacity-40",
        variant === "primary" && "bg-crimson-500 text-white hover:bg-crimson-400",
        variant === "ghost" && "border border-ink-600 bg-ink-700/60 text-parch-100 hover:bg-ink-600",
        variant === "danger" && "border border-crimson-600/60 bg-crimson-600/10 text-crimson-400 hover:bg-crimson-600/25",
        className,
      )}
    />
  );
}

export function Segmented<T extends string>({ value, onChange, options }: { value: T; onChange: (v: T) => void; options: { value: T; label: string; disabled?: boolean; hint?: string }[] }) {
  return (
    <div className="inline-flex w-full rounded-lg border border-ink-600 bg-ink-900 p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          disabled={o.disabled}
          title={o.hint}
          onClick={() => onChange(o.value)}
          className={cn(
            "flex-1 rounded-md px-2 py-1.5 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-35",
            value === o.value ? "bg-crimson-500 text-white shadow" : "text-parch-300 hover:text-white",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Stat({ label, value, sub, tone }: { label: string; value: ReactNode; sub?: ReactNode; tone?: "good" | "warn" | "bad" }) {
  return (
    <div className="rounded-xl border border-ink-600/70 bg-ink-900/60 p-3">
      <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-parch-500">{label}</div>
      <div className={cn("mt-1 text-2xl font-semibold tabular-nums", tone === "good" && "text-emerald-400", tone === "warn" && "text-amber-300", tone === "bad" && "text-crimson-400")}>{value}</div>
      {sub && <div className="mt-0.5 text-xs text-parch-500">{sub}</div>}
    </div>
  );
}

export function Bar({ value, max = 1, className, color = "bg-crimson-500" }: { value: number; max?: number; className?: string; color?: string }) {
  return (
    <div className={cn("h-2 overflow-hidden rounded-full bg-ink-900", className)}>
      <div className={cn("h-full rounded-full transition-all duration-500", color)} style={{ width: `${Math.max(0, Math.min(100, (value / max) * 100))}%` }} />
    </div>
  );
}

export function Pill({ tone = "neutral", children }: { tone?: "neutral" | "good" | "warn" | "bad"; children: ReactNode }) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium",
        tone === "neutral" && "border-ink-600 bg-ink-900/70 text-parch-300",
        tone === "good" && "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
        tone === "warn" && "border-amber-400/40 bg-amber-400/10 text-amber-200",
        tone === "bad" && "border-crimson-500/40 bg-crimson-500/10 text-crimson-400",
      )}
    >
      {children}
    </span>
  );
}

export const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`;

export function Code({ children }: { children: string }) {
  return (
    <div className="group relative">
      <pre className="overflow-x-auto rounded-lg border border-ink-600 bg-ink-950 p-3 pr-16 text-[12px] leading-relaxed text-parch-300">{children}</pre>
      <button onClick={() => navigator.clipboard?.writeText(children)} className="absolute right-2 top-2 rounded border border-ink-600 bg-ink-800 px-2 py-0.5 text-[10px] text-parch-300 opacity-0 transition group-hover:opacity-100">
        copy
      </button>
    </div>
  );
}
