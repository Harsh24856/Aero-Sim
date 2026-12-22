"use client";

import { useState, type FormEvent } from "react";

const SERVICE = process.env.NEXT_PUBLIC_EMAILJS_SERVICE_ID;
const TEMPLATE = process.env.NEXT_PUBLIC_EMAILJS_TEMPLATE_ID;
const PUBLIC_KEY = process.env.NEXT_PUBLIC_EMAILJS_PUBLIC_KEY;

export default function ContactForm() {
  const [status, setStatus] = useState<"idle" | "sending" | "sent" | "error">("idle");
  const [error, setError] = useState("");

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!SERVICE || !TEMPLATE || !PUBLIC_KEY) {
      setStatus("error");
      setError("The contact form is not set up on this server. Please use the email address instead.");
      return;
    }
    const form = event.currentTarget;   // React clears currentTarget once this handler awaits
    const { name, email, subject, message } = Object.fromEntries(new FormData(form)) as Record<string, string>;
    setStatus("sending");
    try {
      const { default: emailjs } = await import("@emailjs/browser");
      await emailjs.send(SERVICE, TEMPLATE, { title: subject, name, email, message, time: new Date().toLocaleString() }, { publicKey: PUBLIC_KEY });
      form.reset();
      setStatus("sent");
    } catch (e) {
      setStatus("error");
      // EmailJS rejects with { status, text }, not an Error.
      setError(`Your message was not sent. ${(e as { text?: string }).text ?? (e instanceof Error ? e.message : "Please try again.")}`);
    }
  }

  return (
    <form onSubmit={submit} className="card grid gap-5 p-6 md:grid-cols-2 md:p-8">
      <label className="grid gap-2 text-sm font-medium text-primary">Name
        <input required name="name" type="text" autoComplete="name" className="field font-normal" />
      </label>
      <label className="grid gap-2 text-sm font-medium text-primary">Email
        <input required name="email" type="email" autoComplete="email" placeholder="you@example.com" className="field font-normal" />
      </label>
      <label className="grid gap-2 text-sm font-medium text-primary md:col-span-2">Subject
        <input required name="subject" type="text" className="field font-normal" />
      </label>
      <label className="grid gap-2 text-sm font-medium text-primary md:col-span-2">Message
        <textarea required name="message" rows={5} placeholder="Which engine or scenario are you working with?" className="field resize-y font-normal" />
      </label>
      <div className="flex flex-col-reverse gap-4 sm:flex-row sm:items-center sm:justify-between md:col-span-2">
        <p role="status" className={`text-sm ${status === "error" ? "text-[#ff9a72]" : "text-[#93d293]"}`}>
          {status === "sent" ? "Message sent. We will reply by email." : status === "error" ? error : ""}
        </p>
        <button type="submit" disabled={status === "sending"} className="btn btn-primary shrink-0">{status === "sending" ? "Sending..." : "Send message"}</button>
      </div>
    </form>
  );
}
