import { mount } from 'svelte';
import App from './App.svelte';

import styles from './management.css?inline';

const sheet = document.createElement('style');
sheet.textContent = styles;
document.head.append(sheet);
mount(App, { target: document.getElementById('dashboard')! });
