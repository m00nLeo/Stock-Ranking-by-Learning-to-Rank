export function LogoMark({ size = 28 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 28 28"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden
    >
      <rect width="28" height="28" rx="8" className="fill-accent" />
      <rect x="6" y="15" width="4" height="7" rx="1.2" className="fill-accent-fg" opacity="0.55" />
      <rect x="12" y="10" width="4" height="12" rx="1.2" className="fill-accent-fg" opacity="0.8" />
      <rect x="18" y="5" width="4" height="17" rx="1.2" className="fill-accent-fg" />
    </svg>
  );
}

export function Logo({ expanded }: { expanded: boolean }) {
  return (
    <div className="flex items-center gap-2 overflow-hidden">
      <LogoMark />
      {expanded && <span className="whitespace-nowrap text-base font-semibold tracking-tight text-fg">Rankfolio</span>}
    </div>
  );
}
