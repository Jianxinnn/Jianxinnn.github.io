"use client";

import { Moon, Sun } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { BrandMark } from "@/components/brand-mark";
import { profile } from "@/content/profile";

function isActiveRoute(pathname: string, href: string) {
  if (href === "/") {
    return pathname === "/";
  }

  return pathname === href || pathname.startsWith(`${href}/`);
}

export function SiteHeader() {
  const pathname = usePathname();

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
        <Link aria-label="Home" className="brand-link" href="/">
          <BrandMark className="brand-logo" />
          <span className="brand-wordmark">{profile.name}</span>
        </Link>
        <div className="header-actions">
          <nav aria-label="Main navigation" className="section-tabs">
            {profile.nav.map((item) => {
              const active = isActiveRoute(pathname, item.href);
              return (
                <Link
                  aria-current={active ? "page" : undefined}
                  className={active ? "site-route-link tab active" : "site-route-link tab"}
                  href={item.href}
                  key={item.href}
                >
                  {item.label}
                </Link>
              );
            })}
          </nav>
          <button
            aria-label="Toggle color theme"
            className="theme-toggle"
            onClick={toggleTheme}
            title="Toggle color theme"
            type="button"
          >
            <Sun aria-hidden="true" className="theme-icon-sun" size={16} strokeWidth={2} />
            <Moon aria-hidden="true" className="theme-icon-moon" size={16} strokeWidth={2} />
          </button>
        </div>
      </div>
    </header>
  );
}
