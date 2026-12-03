/* URL de la API Flask. Cámbiala al desplegar el backend (por ejemplo, "https://mi-backend.onrender.com/api").
 * También se puede pasar en la URL de la página: index.html?api=https://mi-backend/api */
window.PAES_CONFIG = {
  api: new URLSearchParams(location.search).get("api") || "http://localhost:5000/api",
};
