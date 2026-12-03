# RAG en Java avec Spring AI

Code de la vidéo **« Spring AI : créer un RAG en Java (le guide complet) »** de la chaîne
[IT Skills Maker](https://www.youtube.com/@ItSkillsMaker) : https://youtu.be/mG5gq4BUr6U

Un assistant qui répond à partir des conditions générales d'une boutique fictive (Boutique Lumen),
et un banc d'essai qui mesure ce que la vidéo explique : le bon passage est-il retrouvé, selon le
modèle d'embedding et la taille des morceaux ? Que répond le modèle sans RAG, avec RAG, et sur une
question hors du corpus ?

- Spring Boot 4.1.1, Java 21
- Spring AI 2.0.1 : Ollama (chat `mistral`, embeddings `mxbai-embed-large` et `bge-m3`), PGvector

## Ce que contient le dépôt

| Fichier | Rôle |
|---|---|
| `src/main/resources/docs/conditions-generales.md` | le corpus : les conditions générales de la boutique |
| `src/main/resources/questions.tsv` | les questions, la réponse attendue et le passage qui la contient (`HORS_CORPUS` pour une question sans réponse dans le texte) |
| `src/main/java/com/example/assistant/Banc.java` | le banc d'essai (profil Spring `banc`) |

Le banc :
1. indexe le corpus pour chaque modèle d'embedding et chaque taille de morceau (800 et 200 tokens),
   et compte les questions dont le bon passage est retrouvé ;
2. interroge une table indexée avec `bge-m3` en utilisant `mxbai-embed-large` : même nombre de
   dimensions (1024), donc aucune erreur, mais des résultats faux. C'est le piège du changement de
   modèle sans réindexation ;
3. compare les réponses du modèle sans RAG, avec `QuestionAnswerAdvisor` et avec
   `RetrievalAugmentationAdvisor`, y compris sur les questions hors corpus.

## Lancer le banc

Il faut Docker et environ 10 Go de disque pour les modèles.

```bash
# PostgreSQL avec pgvector, sur le port lu par application.properties
docker run -d --name rag-pgvector -p 55433:5432 \
  -e POSTGRES_DB=rag -e POSTGRES_USER=app -e POSTGRES_PASSWORD=secret pgvector/pgvector:pg16

# Ollama et les trois modèles
docker run -d --name rag-ollama -p 11434:11434 ollama/ollama
docker exec rag-ollama ollama pull mistral
docker exec rag-ollama ollama pull mxbai-embed-large
docker exec rag-ollama ollama pull bge-m3

./mvnw spring-boot:run -Dspring-boot.run.profiles=banc
```

Options (dans `application.properties` ou en ligne de commande) : `banc.embeddings`,
`banc.tailles`, et `banc.chat=false` pour ne mesurer que la récupération.

Les identifiants de la base (`app` / `secret`) ne servent qu'à ce conteneur local.

## Note

Ce banc a été écrit en préparant la vidéo, mais il n'a pas été exécuté pour elle (pas assez de
place disque pour les modèles à ce moment-là). Les comportements montrés dans la vidéo viennent de
la documentation et du code de Spring AI 2.0.1. Les chiffres que vous obtiendrez dépendront de vos
modèles.
