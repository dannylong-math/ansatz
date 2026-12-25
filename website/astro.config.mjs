import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";
import { cppDocs } from "varde/starlight";
import options from "./varde.config.mjs";

export default defineConfig({
  // Where GitHub Pages would serve the site. The build fails on a link that lacks the base.
  site: "https://dannylong-math.github.io",
  base: "/ansatz",
  integrations: [
    starlight({
      title: "ansatz",
      social: [{ icon: "github", label: "GitHub", href: "https://github.com/dannylong-math/ansatz" }],
      // varde adds the API reference below this.
      sidebar: [{ label: "Guides", items: [{ autogenerate: { directory: "guides" } }] }],
      plugins: [cppDocs(options)],
    }),
  ],
});
