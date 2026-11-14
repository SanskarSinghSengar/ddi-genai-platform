import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const reuseExistingDependencies = process.env.SIMULATOR_REUSE_FRONTEND_DEPS === '1';
const frontendModules = path.resolve(root, '../frontend/node_modules');

export default {
  server: {
    host: '127.0.0.1',
    port: 5174,
    strictPort: true,
  },
  resolve: reuseExistingDependencies
    ? {
        alias: [
          { find: /^react$/, replacement: path.join(frontendModules, 'react/index.js') },
          { find: /^react-dom\/client$/, replacement: path.join(frontendModules, 'react-dom/client.js') },
        ],
      }
    : undefined,
};
