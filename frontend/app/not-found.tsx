import Link from "next/link";
import GlassNumber from "@/components/GlassNumber";
import Navbar from "@/components/Navbar";

// Next's built-in 404 set black text on this app's near-black body: the page looked empty.
export default function NotFound() {
  return (
    <>
      <Navbar />
      <main id="main" className="wrap flex flex-1 flex-col items-center justify-center pb-16 pt-24 text-center">
        <GlassNumber />
        <h1 className="h2 mt-6">Page not found</h1>
        <p className="lead">Nothing is flying at this address. It may have moved, or the link is mistyped.</p>
        <div className="mt-8 flex flex-wrap justify-center gap-3">
          <Link href="/home" className="btn btn-primary">Back to home</Link>
          <Link href="/engine" className="btn btn-ghost">Pick an engine</Link>
        </div>
      </main>
    </>
  );
}
