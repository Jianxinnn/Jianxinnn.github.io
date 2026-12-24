"use client";

import dynamic from "next/dynamic";
import { type FormEvent, useRef, useState } from "react";
import { Eye, EyeOff, Lock, RotateCcw, Unlock } from "lucide-react";
import { useLanguage } from "@/components/language-provider";
import { uiCopy } from "@/lib/i18n";

const ProtectedArticleBody = dynamic(
  () =>
    import("@/components/protected-article-body").then(
      (module) => module.ProtectedArticleBody
    ),
  {
    loading: () => (
      <div className="mdx-body protected-article-body">
        <p>Preparing article…</p>
      </div>
    ),
    ssr: false
  }
);

type ProtectedArticlePost = {
  slug: string;
  title: string;
  encryptedPath: string;
};

type EncryptedArticleFile = {
  version: 1 | 2;
  algorithm: "AES-GCM";
  kdf: "PBKDF2-SHA-256";
  iterations: number;
  compression?: "gzip" | "none";
  salt: string;
  iv: string;
  ciphertext: string;
};

type DecryptedArticle = {
  version: 1 | 2;
  slug: string;
  title: string;
  summary: string;
  date: string;
  markdown: string;
};

type ProtectedArticleProps = {
  post: ProtectedArticlePost;
};

const decoder = new TextDecoder();
const encoder = new TextEncoder();

class ProtectedLoadError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ProtectedLoadError";
  }
}

function base64ToBytes(value: string) {
  const binary = window.atob(value);
  const bytes = new Uint8Array(binary.length);

  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }

  return bytes;
}

function isEncryptedArticleFile(value: unknown): value is EncryptedArticleFile {
  if (!value || typeof value !== "object") {
    return false;
  }

  const candidate = value as Partial<EncryptedArticleFile>;

  return (
    (candidate.version === 1 || candidate.version === 2) &&
    candidate.algorithm === "AES-GCM" &&
    candidate.kdf === "PBKDF2-SHA-256" &&
    typeof candidate.iterations === "number" &&
    candidate.iterations >= 100_000 &&
    typeof candidate.salt === "string" &&
    typeof candidate.iv === "string" &&
    typeof candidate.ciphertext === "string"
  );
}

function isDecryptedArticle(value: unknown): value is DecryptedArticle {
  if (!value || typeof value !== "object") {
    return false;
  }

  const candidate = value as Partial<DecryptedArticle>;

  return (
    (candidate.version === 1 || candidate.version === 2) &&
    typeof candidate.slug === "string" &&
    typeof candidate.title === "string" &&
    typeof candidate.summary === "string" &&
    typeof candidate.date === "string" &&
    typeof candidate.markdown === "string"
  );
}

async function gunzipBytes(bytes: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream === "undefined") {
    throw new ProtectedLoadError(
      "This browser does not support DecompressionStream for compressed encrypted articles."
    );
  }

  const stream = new Blob([bytes.slice()]).stream().pipeThrough(new DecompressionStream("gzip"));
  const buffer = await new Response(stream).arrayBuffer();
  return new Uint8Array(buffer);
}

async function deriveKey(password: string, encrypted: EncryptedArticleFile) {
  const keyMaterial = await window.crypto.subtle.importKey(
    "raw",
    encoder.encode(password),
    "PBKDF2",
    false,
    ["deriveKey"]
  );

  return window.crypto.subtle.deriveKey(
    {
      name: "PBKDF2",
      hash: "SHA-256",
      salt: base64ToBytes(encrypted.salt),
      iterations: encrypted.iterations
    },
    keyMaterial,
    { name: "AES-GCM", length: 256 },
    false,
    ["decrypt"]
  );
}

async function decryptPayload(
  password: string,
  slug: string,
  encrypted: EncryptedArticleFile
): Promise<DecryptedArticle> {
  const key = await deriveKey(password, encrypted);
  const decryptParams: AesGcmParams = {
    name: "AES-GCM",
    iv: base64ToBytes(encrypted.iv),
    ...(encrypted.version === 2
      ? { additionalData: encoder.encode(`${slug}:v2`) }
      : {})
  };
  const plaintextBuffer = await window.crypto.subtle.decrypt(
    decryptParams,
    key,
    base64ToBytes(encrypted.ciphertext)
  );
  const rawBytes = new Uint8Array(plaintextBuffer);
  const jsonBytes =
    encrypted.compression === "gzip" ? await gunzipBytes(rawBytes) : rawBytes;
  const decrypted = JSON.parse(decoder.decode(jsonBytes));

  if (!isDecryptedArticle(decrypted)) {
    throw new ProtectedLoadError("Decrypted article payload is invalid.");
  }

  return decrypted;
}

export function ProtectedArticle({ post }: ProtectedArticleProps) {
  const { lang } = useLanguage();
  const t = uiCopy[lang].article;
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [article, setArticle] = useState<DecryptedArticle | null>(null);
  const [error, setError] = useState("");
  const [isUnlocking, setIsUnlocking] = useState(false);
  const cachedEncryptedRef = useRef<EncryptedArticleFile | null>(null);

  async function fetchEncryptedFile(): Promise<EncryptedArticleFile> {
    if (cachedEncryptedRef.current) {
      return cachedEncryptedRef.current;
    }

    let response: Response;
    try {
      response = await fetch(post.encryptedPath);
    } catch {
      throw new ProtectedLoadError(
        "Unable to download the encrypted article. Check your network connection and try again."
      );
    }

    if (!response.ok) {
      throw new ProtectedLoadError("Encrypted article file was not found.");
    }

    const encrypted = await response.json();

    if (!isEncryptedArticleFile(encrypted)) {
      throw new ProtectedLoadError("Encrypted article file format is invalid.");
    }

    cachedEncryptedRef.current = encrypted;
    return encrypted;
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");

    if (typeof window === "undefined" || !window.crypto?.subtle) {
      setError("Local decryption requires a secure context (HTTPS or localhost).");
      return;
    }

    setIsUnlocking(true);

    try {
      const encrypted = await fetchEncryptedFile();
      const decrypted = await decryptPayload(password, post.slug, encrypted);

      if (decrypted.slug !== post.slug) {
        throw new ProtectedLoadError("Encrypted article slug does not match this page.");
      }

      setArticle(decrypted);
      setPassword("");
      setShowPassword(false);
    } catch (caught) {
      setArticle(null);
      if (caught instanceof ProtectedLoadError) {
        setError(caught.message);
      } else {
        setError(t.wrongPassword);
      }
    } finally {
      setIsUnlocking(false);
    }
  }

  function handleLock() {
    setArticle(null);
    window.requestAnimationFrame(() => {
      window.dispatchEvent(new Event("article-content-change"));
    });
  }

  if (article) {
    return (
      <section className="protected-article-unlocked">
        <div className="protected-article-toolbar" data-pagefind-ignore>
          <span>{t.unlockedBanner}</span>
          <button onClick={handleLock} type="button">
            <Lock aria-hidden="true" size={14} strokeWidth={2} />
            {t.lock}
          </button>
        </div>
        <ProtectedArticleBody markdown={article.markdown} />
      </section>
    );
  }

  return (
    <section className="protected-article-card" data-pagefind-ignore>
      <div className="protected-article-card-icon" aria-hidden="true">
        <Lock size={18} strokeWidth={2} />
      </div>
      <div className="protected-article-card-copy">
        <h2>{t.protectedTitle}</h2>
        <p>{t.protectedDesc}</p>
      </div>
      <form className="protected-password-form" onSubmit={handleSubmit}>
        <label htmlFor="protected-article-password">{t.passwordLabel}</label>
        <div className="protected-password-row">
          <div className="protected-password-input-wrap">
            <input
              autoComplete="off"
              id="protected-article-password"
              onChange={(event) => setPassword(event.target.value)}
              placeholder={t.passwordPlaceholder}
              required
              type={showPassword ? "text" : "password"}
              value={password}
            />
            <button
              aria-label={showPassword ? t.hidePassword : t.showPassword}
              className="protected-password-visibility"
              onClick={() => setShowPassword((value) => !value)}
              type="button"
            >
              {showPassword ? (
                <EyeOff aria-hidden="true" size={16} strokeWidth={2} />
              ) : (
                <Eye aria-hidden="true" size={16} strokeWidth={2} />
              )}
            </button>
          </div>
          <button className="protected-unlock-button" disabled={isUnlocking} type="submit">
            {isUnlocking ? (
              <RotateCcw aria-hidden="true" className="is-spinning" size={15} strokeWidth={2} />
            ) : (
              <Unlock aria-hidden="true" size={15} strokeWidth={2} />
            )}
            {isUnlocking ? t.unlocking : t.unlock}
          </button>
        </div>
        {error ? (
          <p className="protected-article-error" role="alert">
            {error}
          </p>
        ) : null}
      </form>
    </section>
  );
}
