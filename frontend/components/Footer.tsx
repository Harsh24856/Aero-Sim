import Link from "next/link";

export default function Footer() {
  return (
    <footer className="border-t border-outline-variant/40">
      <div className="wrap flex flex-col justify-between gap-4 py-8 text-sm text-on-surface-variant sm:flex-row sm:items-center">
        <p>&copy; 2026 AERO-SIM</p>
        <div className="flex flex-wrap gap-x-6 gap-y-2">
          <Link className="py-1 transition-colors hover:text-primary" href="/engine">Engine catalogue</Link>
          <Link className="py-1 transition-colors hover:text-primary" href="/engine_info">Technical report</Link>
          <Link className="py-1 transition-colors hover:text-primary" href="/telemetry">Telemetry</Link>
        </div>
      </div>
    </footer>
  );
}
