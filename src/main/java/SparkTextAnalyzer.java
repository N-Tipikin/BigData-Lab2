import org.apache.spark.SparkConf;
import org.apache.spark.api.java.*;
import org.apache.spark.api.java.function.FlatMapFunction;
import scala.Tuple2;

import org.apache.lucene.analysis.CharArraySet;
import org.apache.lucene.analysis.ru.RussianAnalyzer;
import org.apache.lucene.analysis.ru.RussianLightStemmer;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.Charset;
import java.util.*;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

public class SparkTextAnalyzer {
    private static final Pattern TOKEN_SPLIT_PATTERN = Pattern.compile("\\P{L}+");

    private static String loadTextFromResources(String resource) throws Exception {
        InputStream in = SparkTextAnalyzer.class.getClassLoader().getResourceAsStream(resource);
        if (in == null) {
            throw new RuntimeException("File not found in resources: " + resource);
        }

        BufferedReader br = new BufferedReader(
                new InputStreamReader(in, Charset.forName("windows-1251"))
        );

        StringBuilder sb = new StringBuilder();
        String line;
        while ((line = br.readLine()) != null) {
            sb.append(line).append('\n');
        }
        br.close();
        return sb.toString();
    }

    public static void main(String[] args) throws Exception {
        SparkConf conf = new SparkConf()
                .setAppName("SparkTextAnalyzer")
                .setMaster("local[*]");

        JavaSparkContext sc = new JavaSparkContext(conf);

        String fullText = loadTextFromResources("gorky__staruha-izergil.txt");

        List<String> lines = Arrays.stream(fullText.split("\\R"))
                .map(String::trim)
                .filter(s -> !s.isEmpty())
                .collect(Collectors.toList());

        JavaRDD<String> textRDD = sc.parallelize(lines);

        System.out.println("LINES COUNT = " + textRDD.count());

        JavaRDD<String> tokens = textRDD
                .flatMap((FlatMapFunction<String, String>) line ->
                        Arrays.asList(TOKEN_SPLIT_PATTERN.split(line.toLowerCase())).iterator()
                )
                .map(String::trim)
                .filter(w -> !w.isEmpty());

        System.out.println("TOKENS COUNT (raw) = " + tokens.count());

        CharArraySet luceneStop = RussianAnalyzer.getDefaultStopSet();
        Set<String> stopWords = new HashSet<>();
        for (Object o : luceneStop) {
            stopWords.add(o.toString());
        }
        System.out.println("STOP WORDS SIZE (Lucene) = " + stopWords.size());

        JavaRDD<String> cleaned = tokens
                .filter(w -> w.length() > 1)
                .filter(w -> !stopWords.contains(w));

        System.out.println("TOKENS COUNT (cleaned) = " + cleaned.count());

        if (cleaned.isEmpty()) {
            System.out.println("Cleaned RDD is empty — что-то пошло не по плану (кодировка/стоп-слова).");
            sc.close();
            return;
        }

        JavaPairRDD<String, Integer> wordCounts = cleaned
                .mapToPair(word -> new Tuple2<>(word, 1))
                .reduceByKey(Integer::sum);

        long uniqueWords = wordCounts.count();
        System.out.println("UNIQUE WORDS COUNT = " + uniqueWords);

        List<Tuple2<String, Integer>> top50 =
                wordCounts.takeOrdered(50, new SortByCount(false));

        List<Tuple2<String, Integer>> bottom50 =
                wordCounts.takeOrdered(50, new SortByCount(true));

        System.out.println("\n===== TOP 50 MOST FREQUENT WORDS =====");
        top50.forEach(System.out::println);

        System.out.println("\n===== TOP 50 LEAST FREQUENT WORDS =====");
        bottom50.forEach(System.out::println);

        JavaRDD<String> stemmed = cleaned.map(word -> {
            char[] buffer = word.toCharArray();
            RussianLightStemmer stemmer = new RussianLightStemmer();
            int newLen = stemmer.stem(buffer, buffer.length);
            return new String(buffer, 0, newLen);
        });

        System.out.println("STEMMED TOKENS COUNT = " + stemmed.count());

        JavaPairRDD<String, Integer> stemCounts = stemmed
                .mapToPair(stem -> new Tuple2<>(stem, 1))
                .reduceByKey(Integer::sum);

        long uniqueStems = stemCounts.count();
        System.out.println("UNIQUE STEMS COUNT = " + uniqueStems);

        List<Tuple2<String, Integer>> stemTop50 =
                stemCounts.takeOrdered(50, new SortByCount(false));

        List<Tuple2<String, Integer>> stemBottom50 =
                stemCounts.takeOrdered(50, new SortByCount(true));

        System.out.println("\n===== TOP 50 STEMMED WORDS =====");
        stemTop50.forEach(System.out::println);

        System.out.println("\n===== BOTTOM 50 STEMMED WORDS =====");
        stemBottom50.forEach(System.out::println);

        sc.close();
    }

    static class SortByCount implements Comparator<Tuple2<String, Integer>>, java.io.Serializable {
        private final boolean asc;

        public SortByCount(boolean asc) {
            this.asc = asc;
        }

        @Override
        public int compare(Tuple2<String, Integer> a, Tuple2<String, Integer> b) {
            return asc
                    ? Integer.compare(a._2, b._2)
                    : Integer.compare(b._2, a._2);
        }
    }
}