type BrandMarkProps = {
  className?: string;
};

export function BrandMark({ className = "" }: BrandMarkProps) {
  return (
    <svg
      aria-hidden="true"
      className={className ? `brand-mark ${className}` : "brand-mark"}
      fill="none"
      height="28"
      viewBox="0 0 64 64"
      width="28"
      xmlns="http://www.w3.org/2000/svg"
    >
      <path
        d="M28.5 14H46.5V36.5C46.5 45 40.2 51 31.8 51C28.4 51 25.4 49.9 23.1 48"
        stroke="currentColor"
        strokeLinecap="round"
        strokeLinejoin="round"
        strokeWidth="6.8"
      />
      <circle cx="17.8" cy="39" fill="var(--cv-accent)" r="4.5" />
    </svg>
  );
}
