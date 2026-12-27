\getenv app_user TOXICITY_DB_USER
\getenv app_password TOXICITY_DB_PASSWORD

CREATE ROLE :"app_user" LOGIN PASSWORD :'app_password';
GRANT USAGE, CREATE ON SCHEMA public TO :"app_user";
