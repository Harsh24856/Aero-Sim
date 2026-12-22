"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import Image from "next/image";
import Backdrop from "@/components/Backdrop";
import { supabase } from "@/lib/supabase";

/**
 * Where Supabase's password-reset email lands (login page, "Forgot password?"). The
 * Supabase client reads the recovery token from the link and opens a session; the user
 * then chooses a new password here.
 */
export default function ResetPasswordPage() {
  const router = useRouter();
  const [ready, setReady] = useState(false);
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    supabase.auth.getSession().then(({ data }) => { if (data.session) setReady(true); });
    const { data: sub } = supabase.auth.onAuthStateChange((event, session) => {
      if (event === "PASSWORD_RECOVERY" || session) setReady(true);
    });
    return () => sub.subscription.unsubscribe();
  }, []);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    const { error } = await supabase.auth.updateUser({ password });
    setLoading(false);
    if (error) setError(error.message);
    else router.push("/home");
  };

  return (
    <main id="main" className="relative flex min-h-[100dvh] items-center justify-center px-4">
      <Backdrop kind="silk" className="![mask-image:none] opacity-55" />
      <Link href="/home" className="absolute left-5 top-5 opacity-80 transition-opacity hover:opacity-100" aria-label="AERO-SIM home">
        <Image src="/aero-sim-logo-bar.svg" alt="AERO-SIM" width={120} height={28} priority />
      </Link>
      <div className="card enter relative w-full max-w-[420px] !bg-surface p-7">
        <h1 className="font-headline-display text-3xl font-semibold tracking-tight text-primary">Choose a new password</h1>
        {!ready ? (
          <p className="mt-3 leading-relaxed text-on-surface-variant">
            Open this page from the link in your reset email. If the link has expired, <Link href="/login" className="link">request a new one</Link>.
          </p>
        ) : (
          <form onSubmit={submit} className="mt-6">
            <label htmlFor="new-password" className="mb-2 block text-sm font-medium text-primary">New password</label>
            <input id="new-password" type="password" required minLength={6} autoComplete="new-password" value={password}
              onChange={(e) => setPassword(e.target.value)} placeholder="At least 6 characters" className="field" />
            {error && <p role="alert" className="mt-2 text-sm text-[#ff9a72]">{error}</p>}
            <button type="submit" disabled={loading} className="btn btn-primary mt-5 w-full">{loading ? "Saving..." : "Save password"}</button>
          </form>
        )}
      </div>
    </main>
  );
}
