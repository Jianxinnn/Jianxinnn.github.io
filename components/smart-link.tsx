import Link from "next/link";
import type { ReactNode } from "react";

type SmartLinkProps = {
  "aria-label"?: string;
  children: ReactNode;
  className?: string;
  href: string;
  isStaticHtml?: boolean;
  prefetch?: boolean;
};

export function isExternalHref(href: string) {
  return /^https?:\/\//i.test(href);
}

export function SmartLink({
  "aria-label": ariaLabel,
  children,
  className,
  href,
  isStaticHtml = false,
  prefetch = false
}: SmartLinkProps) {
  if (isExternalHref(href)) {
    return (
      <a
        aria-label={ariaLabel}
        className={className}
        href={href}
        rel="noopener noreferrer"
        target="_blank"
      >
        {children}
      </a>
    );
  }

  if (isStaticHtml) {
    return (
      <a aria-label={ariaLabel} className={className} href={href}>
        {children}
      </a>
    );
  }

  return (
    <Link aria-label={ariaLabel} className={className} href={href} prefetch={prefetch}>
      {children}
    </Link>
  );
}
