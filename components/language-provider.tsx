"use client";

import {
  createContext,
  useContext,
  useEffect,
  useLayoutEffect,
  useState,
  type ReactNode
} from "react";
import type { Language } from "@/lib/i18n";

type LanguageContextValue = {
  lang: Language;
  setLang: (next: Language) => void;
  toggleLang: () => void;
};

const LanguageContext = createContext<LanguageContextValue>({
  lang: "en",
  setLang: () => undefined,
  toggleLang: () => undefined
});

const useIsomorphicLayoutEffect =
  typeof window !== "undefined" ? useLayoutEffect : useEffect;

function readInitialLanguage(): Language {
  if (typeof document !== "undefined") {
    const attr = document.documentElement.dataset.lang;
    if (attr === "zh" || attr === "en") {
      return attr;
    }
  }
  try {
    const saved = window.localStorage.getItem("lang");
    if (saved === "zh" || saved === "en") {
      return saved;
    }
  } catch {
    // Ignore restricted storage contexts
  }
  return "en";
}

export function LanguageProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Language>("en");

  useIsomorphicLayoutEffect(() => {
    const initial = readInitialLanguage();
    setLangState(initial);
    document.documentElement.dataset.lang = initial;
    document.documentElement.lang = initial === "zh" ? "zh-CN" : "en";
  }, []);

  function setLang(next: Language) {
    setLangState(next);
    document.documentElement.dataset.lang = next;
    document.documentElement.lang = next === "zh" ? "zh-CN" : "en";
    try {
      window.localStorage.setItem("lang", next);
    } catch {
      // Ignore storage errors
    }
  }

  function toggleLang() {
    setLang(lang === "en" ? "zh" : "en");
  }

  return (
    <LanguageContext.Provider value={{ lang, setLang, toggleLang }}>
      {children}
    </LanguageContext.Provider>
  );
}

export function useLanguage() {
  return useContext(LanguageContext);
}
