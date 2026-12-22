import type { Metadata } from "next";
import { Inter, JetBrains_Mono, Space_Grotesk } from "next/font/google";
import SmoothScroll from "@/components/SmoothScroll";
import "./globals.css";

// Self-hosted at build time: no request to Google, no late font swap.
const inter = Inter({ subsets: ["latin"], variable: "--font-inter" });
const spaceGrotesk = Space_Grotesk({ subsets: ["latin"], variable: "--font-space-grotesk" });
const jetbrainsMono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-jetbrains-mono" });

export const metadata: Metadata = {
  title: "AERO-SIM | UAV engine digital twin",
  description: "Fly four Rotax UAV engines against a healthy twin while AI models name the fault, the bad sensor and the hours left.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`dark ${inter.variable} ${spaceGrotesk.variable} ${jetbrainsMono.variable}`}>
      <body className="app-shell flex flex-col overflow-x-clip font-body-md text-on-surface antialiased selection:bg-tertiary selection:text-black">
        <a href="#main" className="skip-link">Skip to content</a>
        <SmoothScroll />
        {children}
      </body>
    </html>
  );
}
