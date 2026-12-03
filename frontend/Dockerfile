# Frontend estático en nginx. nginx también hace de proxy de /api/ hacia el servicio "backend" del docker compose.
FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html /usr/share/nginx/html/
COPY css /usr/share/nginx/html/css
COPY js /usr/share/nginx/html/js
COPY vendor /usr/share/nginx/html/vendor
# Detrás del proxy la API está en el mismo origen: /api (se puede seguir cambiando con ?api=...)
RUN printf '%s\n' \
  'window.PAES_CONFIG = {' \
  '  api: new URLSearchParams(location.search).get("api") || "/api",' \
  '};' > /usr/share/nginx/html/js/config.js
