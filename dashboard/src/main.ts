import { mount, unmount } from 'svelte';
import styles from './app.css?inline';
import App from './App.svelte';

// The master owns authentication, navigation and worker selection.
class ActivityPanel extends HTMLElement {
  private app?: ReturnType<typeof mount>;
  connectedCallback() {
    const root = this.shadowRoot ?? this.attachShadow({ mode: 'open' });
    const style = document.createElement('style');
    style.textContent = styles;
    const components = document.createElement('link');
    components.rel = 'stylesheet';
    components.href = '/dashboard/activity.css';
    root.replaceChildren(style, components);
    this.app = mount(App, { target: root });
  }
  disconnectedCallback() {
    if (this.app) void unmount(this.app);
  }
}
customElements.define('rune-activity', ActivityPanel);
