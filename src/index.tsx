import { render } from "@solidjs/web";
import { App } from "./app";
import "./styles.css";

const root = document.getElementById("root");
if (root === null) {
  document.body.textContent = "3d-cat-gan: #root is missing from the page.";
} else {
  render(() => <App />, root);
}
