"use client";

import { Moon, Sun } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { BrandMark } from "@/components/brand-mark";
import { useLanguage } from "@/components/language-provider";
import { profile } from "@/content/profile";
import { uiCopy } from "@/lib/i18n";

function isActiveRoute(pathname: string, href: string) {
  if (href === "/") {
    return pathname === "/";
  }

  return pathname === href || pathname.startsWith(`${href}/`);
}

export function SiteHeader() {
  const pathname = usePathname();
  const { lang, toggleLang } = useLanguage();
  const navLabels = uiCopy[lang].nav;

  function toggleTheme() {
    const current = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
    const nextTheme = current === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = nextTheme;
    try {
      window.localStorage.setItem("theme", nextTheme);
    } catch {
      // Ignore storage failures in private browsing or restricted contexts.
    }
  }

  return (
    <header className="site-header">
      <div className="topbar">
        <Link aria-label={lang === "zh" ? "首页" : "Home"} className="brand-link" href="/">
          <BrandMark className="brand-logo" />
        </Link>
        <div className="header-actions">
          <nav
            aria-label={lang === "zh" ? "主导航" : "Main navigation"}
            className="section-tabs"
          >
            {profile.nav.map((item) => {
              const active = isActiveRoute(pathname, item.href);
              return (
                <Link
                  aria-current={active ? "page" : undefined}
                  className={active ? "site-route-link tab active" : "site-route-link tab"}
                  href={item.href}
                  key={item.href}
                >
                  {navLabels[item.href] ?? item.label}
                </Link>
              );
            })}
          </nav>
          <span aria-hidden="true" className="header-divider" />
          <button
            aria-label={lang === "zh" ? "Switch to English" : "切换为中文"}
            className="lang-toggle"
            onClick={toggleLang}
            title={lang === "zh" ? "Switch to English" : "切换为中文"}
            type="button"
          >
            {lang === "zh" ? "EN" : "中文"}
          </button>
          <button
            aria-label={lang === "zh" ? "切换深浅主题" : "Toggle color theme"}
            className="theme-toggle"
            onClick={toggleTheme}
            title={lang === "zh" ? "切换深浅主题" : "Toggle color theme"}
            type="button"
          >
            <Sun aria-hidden="true" className="theme-icon-sun" size={16} strokeWidth={1.9} />
            <Moon aria-hidden="true" className="theme-icon-moon" size={16} strokeWidth={1.9} />
          </button>
        </div>
      </div>
    </header>
  );
}
