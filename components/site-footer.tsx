import Link from "next/link";
import { profile } from "@/content/profile";

export function SiteFooter() {
  const year = new Date().getUTCFullYear();

  return (
    <footer className="site-footer">
      <div className="footer-inner">
        <p>© {year} {profile.name}</p>
        <div className="footer-links">
          <Link href="/about" prefetch={false}>About</Link>
          <Link href="/blog" prefetch={false}>Blog</Link>
          <Link href="/notes" prefetch={false}>Notes</Link>
          <Link href="/readings" prefetch={false}>Readings</Link>
          <Link href="/archive" prefetch={false}>Archive</Link>
          <a href="/rss.xml">RSS</a>
          <a href={`mailto:${profile.email}`}>Contact</a>
        </div>
      </div>
    </footer>
  );
}
