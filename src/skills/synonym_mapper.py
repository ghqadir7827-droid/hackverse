"""
Synonym and Alias Mapper for Skill Normalization.
Fulfills Step 5.
Maps raw skill tokens and variations to standardized canonical titles based on ESCO v1.1.
"""

import re
from typing import Dict, List, Optional, Tuple, Any


# Synonym and Alias Index based on ESCO v1.1 & O*NET
SYNONYM_TAXONOMY: Dict[str, Dict] = {
    # Programming & Scripting
    "javascript": {
        "canonical": "JavaScript",
        "aliases": ["javascript", "js", "ecmascript", "es6", "es6+", "vanilla js", "java script"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_js_001",
    },
    "typescript": {
        "canonical": "TypeScript",
        "aliases": ["typescript", "ts"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_ts_002",
    },
    "python": {
        "canonical": "Python",
        "aliases": ["python", "python3", "python 3", "py", "cpython"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_py_003",
    },
    "java": {
        "canonical": "Java",
        "aliases": ["java", "core java", "java 8", "java 11", "java 17", "java 21"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_java_004",
    },
    "c++": {
        "canonical": "C++",
        "aliases": ["c++", "cpp", "c/c++", "c plus plus"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_cpp_005",
    },
    "c#": {
        "canonical": "C#",
        "aliases": ["c#", "c-sharp", "csharp", ".net", "dotnet"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_csharp_006",
    },
    "go": {
        "canonical": "Go",
        "aliases": ["go", "golang", "go-lang"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_go_007",
    },
    "rust": {
        "canonical": "Rust",
        "aliases": ["rust", "rustlang"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_rust_008",
    },
    "sql": {
        "canonical": "SQL",
        "aliases": ["sql", "ansi sql", "relational database", "rdbms"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_sql_009",
    },

    # Frameworks & Runtimes
    "fastapi": {
        "canonical": "FastAPI",
        "aliases": ["fastapi", "fast api", "fast-api"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_fastapi_010",
    },
    "flask": {
        "canonical": "Flask",
        "aliases": ["flask", "flask-restful"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_flask_011",
    },
    "django": {
        "canonical": "Django",
        "aliases": ["django", "django rest framework", "drf"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_django_012",
    },
    "react": {
        "canonical": "React",
        "aliases": ["react", "react.js", "reactjs", "react js"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_react_013",
    },
    "next.js": {
        "canonical": "Next.js",
        "aliases": ["next.js", "nextjs", "next js", "next 13", "next 14"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_next_014",
    },
    "node.js": {
        "canonical": "Node.js",
        "aliases": ["node.js", "nodejs", "node js", "node"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_node_015",
    },
    "spring boot": {
        "canonical": "Spring Boot",
        "aliases": ["spring boot", "springboot", "spring-boot", "spring framework"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_spring_016",
    },

    # Cloud & DevOps
    "docker": {
        "canonical": "Docker",
        "aliases": ["docker", "dockerfile", "containers", "containerization"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_docker_017",
    },
    "kubernetes": {
        "canonical": "Kubernetes",
        "aliases": ["kubernetes", "k8s", "helm", "kube"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_k8s_018",
    },
    "aws": {
        "canonical": "AWS",
        "aliases": ["aws", "amazon web services", "ec2", "s3", "lambda", "eks", "ecs"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_aws_019",
    },
    "gcp": {
        "canonical": "Google Cloud Platform",
        "aliases": ["gcp", "google cloud", "google cloud platform", "bigquery", "gke"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_gcp_020",
    },
    "azure": {
        "canonical": "Microsoft Azure",
        "aliases": ["azure", "microsoft azure", "azure devops", "aks"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_azure_021",
    },
    "terraform": {
        "canonical": "Terraform",
        "aliases": ["terraform", "iac", "infrastructure as code"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_tf_022",
    },
    "ci/cd": {
        "canonical": "CI/CD",
        "aliases": ["ci/cd", "ci cd", "continuous integration", "continuous deployment", "github actions", "gitlab ci", "jenkins"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_cicd_023",
    },

    # Databases & Big Data
    "postgresql": {
        "canonical": "PostgreSQL",
        "aliases": ["postgresql", "postgres", "psql"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_pg_024",
    },
    "mongodb": {
        "canonical": "MongoDB",
        "aliases": ["mongodb", "mongo", "nosql"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_mongo_025",
    },
    "redis": {
        "canonical": "Redis",
        "aliases": ["redis", "caching", "in-memory database"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_redis_026",
    },
    "kafka": {
        "canonical": "Apache Kafka",
        "aliases": ["kafka", "apache kafka", "event streaming", "rabbitmq"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_kafka_027",
    },
    "spark": {
        "canonical": "Apache Spark",
        "aliases": ["spark", "pyspark", "apache spark"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_spark_028",
    },

    # AI & Machine Learning
    "machine learning": {
        "canonical": "Machine Learning",
        "aliases": ["machine learning", "ml", "statistical modeling"],
        "ontology": "O*NET",
        "skill_id": "onet_skill_ml_029",
    },
    "deep learning": {
        "canonical": "Deep Learning",
        "aliases": ["deep learning", "dl", "neural networks", "ann", "cnn"],
        "ontology": "O*NET",
        "skill_id": "onet_skill_dl_030",
    },
    "pytorch": {
        "canonical": "PyTorch",
        "aliases": ["pytorch", "torch"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_torch_031",
    },
    "transformers": {
        "canonical": "Transformers",
        "aliases": ["transformers", "hugging face", "bert", "sentence-transformers", "llms"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_trans_032",
    },
    "nlp": {
        "canonical": "Natural Language Processing",
        "aliases": ["nlp", "natural language processing", "text mining"],
        "ontology": "O*NET",
        "skill_id": "onet_skill_nlp_033",
    },

    # Architecture & Practices
    "rest apis": {
        "canonical": "REST APIs",
        "aliases": ["rest apis", "rest", "restful", "rest api", "web services", "api design"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_rest_034",
    },
    "microservices": {
        "canonical": "Microservices",
        "aliases": ["microservices", "microservice architecture", "distributed systems"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_micro_035",
    },
    "git": {
        "canonical": "Git",
        "aliases": ["git", "github", "gitlab", "version control"],
        "ontology": "ESCO",
        "skill_id": "esco_skill_git_036",
    },
}


class SynonymMapper:
    """Resolves aliases and variations to canonical skill records."""

    def __init__(self):
        self.lookup: Dict[str, Dict] = {}
        for entry in SYNONYM_TAXONOMY.values():
            canonical = entry["canonical"]
            record = {
                "canonical": canonical,
                "ontology": entry["ontology"],
                "skill_id": entry["skill_id"],
            }
            for alias in entry["aliases"]:
                cleaned = self._clean(alias)
                self.lookup[cleaned] = record

    @staticmethod
    def _clean(token: str) -> str:
        t = token.lower().strip()
        t = re.sub(r"[\s_]+", " ", t)
        return t

    def map_synonym(self, raw_token: str) -> Optional[Dict[str, Any]]:
        cleaned = self._clean(raw_token)
        if cleaned in self.lookup:
            res = self.lookup[cleaned].copy()
            res["raw_skill"] = raw_token
            res["confidence"] = 0.95
            return res

        # Strip .js or .ts suffix fallback
        simplified = re.sub(r"\.(js|ts)$", "", cleaned)
        if simplified in self.lookup:
            res = self.lookup[simplified].copy()
            res["raw_skill"] = raw_token
            res["confidence"] = 0.90
            return res

        return None
