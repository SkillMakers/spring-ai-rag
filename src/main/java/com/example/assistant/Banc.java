package com.example.assistant;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.vectorstore.QuestionAnswerAdvisor;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.ollama.OllamaEmbeddingModel;
import org.springframework.ai.ollama.api.OllamaApi;
import org.springframework.ai.ollama.api.OllamaEmbeddingOptions;
import org.springframework.ai.rag.advisor.RetrievalAugmentationAdvisor;
import org.springframework.ai.rag.retrieval.search.VectorStoreDocumentRetriever;
import org.springframework.ai.reader.TextReader;
import org.springframework.ai.transformer.splitter.TokenTextSplitter;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.pgvector.PgVectorStore;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.CommandLineRunner;
import org.springframework.context.annotation.Profile;
import org.springframework.core.io.ClassPathResource;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Component;

/**
 * Banc d'essai de la video RAG : mesure la recuperation (le bon passage est-il retrouve ?)
 * selon le modele d'embedding et la taille des morceaux, puis compare les reponses du modele
 * sans RAG, avec RAG, et sur des questions hors corpus.
 */
@Component
@Profile("banc")
class Banc implements CommandLineRunner {

	record Q(String question, String attendu, String indice) {
		boolean horsCorpus() { return "HORS_CORPUS".equals(attendu); }
	}

	private final JdbcTemplate jdbc;
	private final ChatClient.Builder chatClientBuilder;
	private final OllamaApi ollamaApi;

	@Value("${banc.embeddings:mxbai-embed-large,bge-m3}") List<String> embeddings;
	@Value("${banc.tailles:800,200}") List<Integer> tailles;
	@Value("${banc.chat:true}") boolean chat;

	Banc(JdbcTemplate jdbc, ChatClient.Builder chatClientBuilder,
			@Value("${spring.ai.ollama.base-url}") String baseUrl) {
		this.jdbc = jdbc;
		this.chatClientBuilder = chatClientBuilder;
		this.ollamaApi = OllamaApi.builder().baseUrl(baseUrl).build();
	}

	@Override
	public void run(String... args) throws Exception {
		List<Q> questions = lireQuestions();
		List<Document> documents = new TextReader(new ClassPathResource("docs/conditions-generales.md")).get();

		PgVectorStore meilleur = null;
		int meilleurScore = -1;
		for (String modele : embeddings) {
			EmbeddingModel embeddingModel = embedding(modele);
			for (int taille : tailles) {
				PgVectorStore store = indexer(modele, embeddingModel, taille, documents);
				int score = evaluerRecuperation(modele + " / " + taille + " tokens", store, questions);
				if (score > meilleurScore) {
					meilleurScore = score;
					meilleur = store;
				}
			}
		}

		// Changer de modele d'embedding sans reindexer : meme nombre de dimensions, aucune erreur
		if (embeddings.size() >= 2) {
			String indexeAvec = embeddings.get(1);
			String interrogeAvec = embeddings.get(0);
			PgVectorStore melange = PgVectorStore.builder(jdbc, embedding(interrogeAvec))
				.vectorTableName(table(indexeAvec, tailles.get(0)))
				.dimensions(embedding(interrogeAvec).dimensions())
				.build();
			melange.afterPropertiesSet();
			evaluerRecuperation("MELANGE : indexe avec " + indexeAvec + ", interroge avec " + interrogeAvec, melange, questions);
		}

		if (chat && meilleur != null) {
			comparerReponses(meilleur, questions);
		}
	}

	private EmbeddingModel embedding(String modele) {
		return OllamaEmbeddingModel.builder()
			.ollamaApi(ollamaApi)
			.options(OllamaEmbeddingOptions.builder().model(modele).build())
			.build();
	}

	private String table(String modele, int taille) {
		return "vs_" + modele.replaceAll("[^a-z0-9]", "_") + "_" + taille;
	}

	private PgVectorStore indexer(String modele, EmbeddingModel embeddingModel, int taille, List<Document> documents)
			throws Exception {
		String table = table(modele, taille);
		jdbc.execute("drop table if exists " + table);
		int dimensions = embeddingModel.dimensions();
		PgVectorStore store = PgVectorStore.builder(jdbc, embeddingModel)
			.vectorTableName(table)
			.dimensions(dimensions)
			.initializeSchema(true)
			.build();
		store.afterPropertiesSet();

		List<Document> morceaux = TokenTextSplitter.builder().withChunkSize(taille).build().apply(documents);
		long debut = System.nanoTime();
		store.add(morceaux);
		long ms = (System.nanoTime() - debut) / 1_000_000;
		int caracteres = morceaux.stream().mapToInt(d -> d.getText().length()).sum();
		System.out.printf("%n=== INDEXATION %s / %d tokens : %d morceaux, %d dimensions, %d ms, %d caracteres en moyenne%n",
				modele, taille, morceaux.size(), dimensions, ms, caracteres / Math.max(1, morceaux.size()));
		return store;
	}

	private int evaluerRecuperation(String nom, PgVectorStore store, List<Q> questions) {
		System.out.printf("%n=== RECUPERATION %s (topK 4)%n", nom);
		int trouves = 0;
		int total = 0;
		for (Q q : questions) {
			List<Document> resultats = store.similaritySearch(SearchRequest.builder().query(q.question()).topK(4).build());
			double meilleur = resultats.isEmpty() || resultats.get(0).getScore() == null ? 0 : resultats.get(0).getScore();
			if (q.horsCorpus()) {
				System.out.printf("  HORS  score max %.3f | %s%n", meilleur, q.question());
				continue;
			}
			total++;
			int rang = -1;
			for (int i = 0; i < resultats.size(); i++) {
				if (resultats.get(i).getText().contains(q.indice())) {
					rang = i + 1;
					break;
				}
			}
			if (rang > 0) {
				trouves++;
			}
			System.out.printf("  %s rang %s score max %.3f | %s%n", rang > 0 ? "OK  " : "RATE", rang > 0 ? rang : "-",
					meilleur, q.question());
		}
		System.out.printf("  => %d/%d passages retrouves%n", trouves, total);
		return trouves;
	}

	private void comparerReponses(PgVectorStore store, List<Q> questions) {
		ChatClient chatClient = chatClientBuilder.build();
		QuestionAnswerAdvisor qa = QuestionAnswerAdvisor.builder(store)
			.searchRequest(SearchRequest.builder().topK(4).build())
			.build();
		RetrievalAugmentationAdvisor rag = RetrievalAugmentationAdvisor.builder()
			.documentRetriever(VectorStoreDocumentRetriever.builder()
				.vectorStore(store)
				.similarityThreshold(0.50)
				.topK(4)
				.build())
			.build();

		for (Q q : questions) {
			System.out.printf("%n=== QUESTION %s%n  attendu : %s%n", q.question(), q.attendu());
			repondre("SANS RAG", () -> chatClient.prompt().user(q.question()).call().content());
			repondre("QuestionAnswerAdvisor", () -> chatClient.prompt().advisors(qa).user(q.question()).call().content());
			if (q.horsCorpus()) {
				repondre("RetrievalAugmentationAdvisor (seuil 0.50)",
						() -> chatClient.prompt().advisors(rag).user(q.question()).call().content());
			}
		}
	}

	private void repondre(String mode, java.util.function.Supplier<String> appel) {
		long debut = System.nanoTime();
		String reponse = appel.get();
		long s = (System.nanoTime() - debut) / 1_000_000_000;
		System.out.printf("  [%s, %d s] %s%n", mode, s, reponse.replace('\n', ' '));
	}

	private List<Q> lireQuestions() throws Exception {
		List<Q> questions = new ArrayList<>();
		String contenu = new ClassPathResource("questions.tsv").getContentAsString(StandardCharsets.UTF_8);
		for (String ligne : contenu.lines().skip(1).toList()) {
			String[] champs = ligne.split("\t", -1);
			if (champs.length >= 3) {
				questions.add(new Q(champs[0], champs[1], champs[2]));
			}
		}
		return questions;
	}

}
