import type { Metadata } from "next";
import { ProjectsView } from "@/components/projects-view";
import { projects } from "@/content/projects";

export const metadata: Metadata = {
  title: "Projects",
  description:
    "Research models, computational workflows, and software tools built by Jianxin Tang.",
  alternates: {
    canonical: "/projects/"
  }
};

export default function ProjectsPage() {
  return <ProjectsView projects={projects} />;
}
