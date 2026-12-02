import { defineConfig } from "vite";
import solid from "@solidjs/vite-plugin";

export default defineConfig({
  base: "./",
  plugins: [solid()],
  server: {
    host: "127.0.0.1",
  },
  build: {
    target: "es2022",
  },
});
