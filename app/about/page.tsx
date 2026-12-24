import type { Metadata } from "next";
import { ArrowUpRight, Mail } from "lucide-react";
import { Fragment } from "react";
import { GitHubIcon, GoogleScholarIcon } from "@/components/brand-icons";
import { profile } from "@/content/profile";

export const metadata: Metadata = {
  title: "About",
  description: profile.bio[0],
  alternates: {
    canonical: "/about/"
  }
};

const researchTopics = [
  "AI for Science",
  "Computational Biology",
  "Protein Design",
  "Research Systems"
];

function renderAuthors(authors: string) {
  const parts = authors.split(/(J Tang)/g);

  return parts.map((part, index) =>
    part === "J Tang" ? (
      <strong className="author-self" key={index}>
        {part}
      </strong>
    ) : (
      <Fragment key={index}>{part}</Fragment>
    )
  );
}

export default function AboutPage() {
  const githubLink = profile.links.find((link) => link.label === "GitHub");
  const scholarLink = profile.links.find((link) => link.label === "Google Scholar");

  return (
    <div className="about-page">
      <section className="about-hero">
        <aside className="about-portrait-column" aria-label="Profile portrait and contacts">
          <div className="portrait-frame">
            <img
              alt={`${profile.name} portrait`}
              className="profile-card-photo"
              decoding="async"
              fetchPriority="high"
              height={658}
              src={profile.assets.avatar}
              width={720}
            />
          </div>
          <p className="portrait-location">{profile.location} · ECNU</p>
          <nav aria-label="Contact links" className="about-contact-list">
            {githubLink ? (
              <a
                href={githubLink.href}
                rel="noopener noreferrer"
                target="_blank"
              >
                <GitHubIcon size={14} />
                <span>GitHub</span>
                <ArrowUpRight aria-hidden="true" size={12} strokeWidth={1.85} />
              </a>
            ) : null}
            {scholarLink ? (
              <a
                href={scholarLink.href}
                rel="noopener noreferrer"
                target="_blank"
              >
                <GoogleScholarIcon size={14} />
                <span>Google Scholar</span>
                <ArrowUpRight aria-hidden="true" size={12} strokeWidth={1.85} />
              </a>
            ) : null}
            <a href={`mailto:${profile.email}`}>
              <Mail aria-hidden="true" size={14} strokeWidth={1.85} />
              <span>{profile.email}</span>
            </a>
          </nav>
        </aside>

        <div className="about-intro">
          <p className="eyebrow">About</p>
          <h1>{profile.name}</h1>
          <p className="about-role">{profile.role}</p>
          <div className="about-prose">
            {profile.bio.map((paragraph) => (
              <p key={paragraph}>{paragraph}</p>
            ))}
          </div>
          <p aria-label="Research focus" className="about-topics-line">
            {researchTopics.join(" · ")}
          </p>
        </div>
      </section>

      <section className="about-block">
        <div className="about-section-label">
          <p className="eyebrow">Background</p>
          <h2>Experience</h2>
        </div>
        <div className="timeline-list">
          {profile.experience.map((item) => (
            <article className="timeline-item" key={`${item.role}-${item.period}`}>
              <div className="timeline-marker" aria-hidden="true" />
              <div className="timeline-content">
                <div className="timeline-top">
                  <h3>{item.role}</h3>
                  <span className="timeline-period">{item.period}</span>
                </div>
                <p className="timeline-place">{item.place}</p>
                <p className="timeline-desc">{item.description}</p>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="about-block publication-block">
        <div className="about-section-label">
          <p className="eyebrow">Selected work</p>
          <h2>Publications</h2>
        </div>
        <div className="publication-list">
          {profile.publications.map((publication) => (
            <article className="publication-item" key={`${publication.year}-${publication.title}`}>
              <div className="publication-year">{publication.year}</div>
              <div className="publication-main">
                <h3>{publication.title}</h3>
                <p className="publication-authors">{renderAuthors(publication.authors)}</p>
                <div className="publication-bottom">
                  <p className="publication-venue">{publication.venue}</p>
                  {publication.links.length ? (
                    <div className="publication-links">
                      {publication.links.map((link) => (
                        <a
                          href={link.href}
                          key={link.label}
                          rel="noopener noreferrer"
                          target="_blank"
                        >
                          <span>{link.label}</span>
                          <ArrowUpRight aria-hidden="true" size={12} strokeWidth={1.9} />
                        </a>
                      ))}
                    </div>
                  ) : null}
                </div>
              </div>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
