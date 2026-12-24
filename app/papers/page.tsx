import type { Metadata } from "next";
import ReadingsPage from "@/app/readings/page";

export const metadata: Metadata = {
  title: "Readings",
  alternates: {
    canonical: "/readings/"
  },
  robots: {
    index: false,
    follow: true
  }
};

export default ReadingsPage;
