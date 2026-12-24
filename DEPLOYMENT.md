# Deploying on Render

The repository includes a Render Blueprint (`render.yaml`) for a free Python web
service. It serves the game and its API together; no separate static-site service
or database is required.

1. Push this repository to GitHub.
2. In Render, choose **New** → **Blueprint**, connect the repository, and deploy
   the `whist-trainer` service defined in `render.yaml`.
3. Open the `onrender.com` URL Render assigns to the service.

The free service sleeps after 15 minutes without traffic and can take about a
minute to wake on the next visit. Free instances are intended for hobby use and
have limited resources. The app is publicly accessible, so anyone with the URL
can use its API.
