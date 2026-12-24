import type { Metadata } from "next";
import { JetBrains_Mono, Newsreader, Plus_Jakarta_Sans } from "next/font/google";
import { LanguageProvider } from "@/components/language-provider";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import { profile } from "@/content/profile";
import "./globals.css";

const newsreader = Newsreader({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  style: ["normal", "italic"],
  variable: "--font-serif",
  display: "swap"
});

const plusJakartaSans = Plus_Jakarta_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700", "800"],
  variable: "--font-sans",
  display: "swap"
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-mono",
  display: "swap"
});

const siteUrl = profile.newsletter.siteUrl.replace(/\/+$/, "");

export const metadata: Metadata = {
  metadataBase: new URL(siteUrl),
  title: {
    default: `${profile.name} | Personal Profile`,
    template: `%s | ${profile.name}`
  },
  description: profile.intro,
  authors: [{ name: profile.name, url: siteUrl }],
  alternates: {
    canonical: "/",
    types: {
      "application/rss+xml": `${siteUrl}/rss.xml`
    }
  },
  openGraph: {
    type: "website",
    siteName: profile.siteTitle,
    title: `${profile.name} | Personal Profile`,
    description: profile.intro,
    url: siteUrl,
    images: [
      {
        url: profile.assets.avatar,
        alt: profile.name
      }
    ]
  },
  twitter: {
    card: "summary",
    title: `${profile.name} | Personal Profile`,
    description: profile.intro,
    images: [profile.assets.avatar]
  },
  icons: {
    icon: [{ url: `${profile.assets.logo}?v=2`, type: "image/svg+xml" }]
  }
};

export default function RootLayout({
  children
}: Readonly<{
  children: React.ReactNode;
}>) {
  const initScript = `
    (() => {
      try {
        const savedTheme = window.localStorage.getItem("theme");
        const theme = savedTheme === "dark" || savedTheme === "light"
          ? savedTheme
          : window.matchMedia("(prefers-color-scheme: dark)").matches
            ? "dark"
            : "light";
        document.documentElement.dataset.theme = theme;

        const savedLang = window.localStorage.getItem("lang");
        const lang = savedLang === "zh" || savedLang === "en" ? savedLang : "en";
        document.documentElement.dataset.lang = lang;
        document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
      } catch {
        document.documentElement.dataset.theme = "light";
        document.documentElement.dataset.lang = "en";
      }
    })();
  `;

  return (
    <html
      className={`${newsreader.variable} ${plusJakartaSans.variable} ${jetbrainsMono.variable}`}
      lang="en"
      suppressHydrationWarning
    >
      <body>
        <script dangerouslySetInnerHTML={{ __html: initScript }} />
        <LanguageProvider>
          <a className="skip-link" href="#main-content">
            Skip to content
          </a>
          <SiteHeader />
          <main id="main-content">{children}</main>
          <SiteFooter />
        </LanguageProvider>
      </body>
    </html>
  );
}
