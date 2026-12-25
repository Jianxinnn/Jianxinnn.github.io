"use client";

import { Menu, Moon, Sun, X } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState } from "react";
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
  const [menuOpen, setMenuOpen] = useState(false);
  const prevPathnameRef = useRef(pathname);
  const isPopStateRef = useRef(false);

  useEffect(() => {
    function handlePopState() {
      isPopStateRef.current = true;
    }

    window.addEventListener("popstate", handlePopState);
    return () => window.removeEventListener("popstate", handlePopState);
  }, []);

  useEffect(() => {
    setMenuOpen(false);
    if (prevPathnameRef.current !== pathname) {
      prevPathnameRef.current = pathname;
      const fromHistory = isPopStateRef.current;
      isPopStateRef.current = false;

      if (!fromHistory && !window.location.hash) {
        window.scrollTo({ top: 0, left: 0, behavior: "instant" });
      }
    }
  }, [pathname]);

  useEffect(() => {
    if (!menuOpen) return;

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setMenuOpen(false);
      }
    }

    const mq = window.matchMedia("(min-width: 641px)");
    function handleMediaChange(event: MediaQueryListEvent) {
      if (event.matches) {
        setMenuOpen(false);
      }
    }

    window.addEventListener("keydown", handleKeyDown);
    mq.addEventListener("change", handleMediaChange);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      mq.removeEventListener("change", handleMediaChange);
    };
  }, [menuOpen]);

  function handleNavClick(href: string) {
    setMenuOpen(false);
    if (isActiveRoute(pathname, href) && window.scrollY > 0) {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }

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
    <>
      <header className="site-header">
        <div className="topbar">
          <Link
            aria-label={lang === "zh" ? "首页" : "Home"}
            className="brand-link"
            href="/"
            onClick={() => handleNavClick("/")}
          >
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
                    onClick={() => handleNavClick(item.href)}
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
            <button
              aria-controls="mobile-nav-drawer"
              aria-expanded={menuOpen}
              aria-label={
                menuOpen
                  ? lang === "zh"
                    ? "关闭导航菜单"
                    : "Close navigation menu"
                  : lang === "zh"
                    ? "打开导航菜单"
                    : "Open navigation menu"
              }
              className="mobile-menu-toggle"
              onClick={() => setMenuOpen((prev) => !prev)}
              type="button"
            >
              {menuOpen ? (
                <X aria-hidden="true" size={18} strokeWidth={1.85} />
              ) : (
                <Menu aria-hidden="true" size={18} strokeWidth={1.85} />
              )}
            </button>
          </div>
        </div>
      </header>
      {menuOpen ? (
        <>
          <div
            aria-hidden="true"
            className="mobile-nav-backdrop"
            onClick={() => setMenuOpen(false)}
          />
          <nav
            aria-label={lang === "zh" ? "移动端主导航" : "Mobile navigation"}
            className="mobile-nav-drawer"
            id="mobile-nav-drawer"
          >
            <div className="mobile-nav-list">
              {profile.nav.map((item) => {
                const active = isActiveRoute(pathname, item.href);
                return (
                  <Link
                    aria-current={active ? "page" : undefined}
                    className={active ? "mobile-nav-link active" : "mobile-nav-link"}
                    href={item.href}
                    key={item.href}
                    onClick={() => handleNavClick(item.href)}
                  >
                    <span>{navLabels[item.href] ?? item.label}</span>
                  </Link>
                );
              })}
            </div>
          </nav>
        </>
      ) : null}
    </>
  );
}
