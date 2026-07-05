"""
Global constants shared across the application.
"""

PACKAGE_FILES = {"package.json", "go.mod", "pyproject.toml", "__init__.py"}

# Normalized language mapping for extracted entities and code blocks.
# Maps file extensions and aliases to the canonical language name.
LANGUAGE_MAPPING = {
    "ts": "typescript",
    "tsx": "typescript",
    "js": "typescript",
    "jsx": "typescript",
    "mjs": "typescript",
    "mts": "typescript",
    "cjs": "typescript",
    "cts": "typescript",
    "py": "python",
    "go": "go",
    "golang": "go",
    "java": "java",
    "rb": "ruby",
}

# Maps known frameworks to their base language parsers
FRAMEWORK_MAPPING = {
    "react": "tsx",
    "vue": "tsx",
    "angular": "typescript",
    "svelte": "tsx",
    "next": "tsx",
    "nextjs": "tsx",
    "express": "typescript",
    "django": "python",
    "flask": "python",
    "fastapi": "python",
    "spring": "java",
    "springboot": "java",
    "rails": "ruby",
    "gin": "go",
    "fiber": "go"
}

# Languages that Tree-sitter can parse for AST-based code block extraction
AST_SUPPORTED_LANGUAGES = {
    "typescript", "ts", "javascript", "js",
    "python", "py",
    "go", "golang",
    "java",
    "ruby", "rb",
    "jsx", "tsx",
} | set(FRAMEWORK_MAPPING.keys())

# Languages we have code entity extractors for (skip all others)
SUPPORTED_LANGUAGES = {
    "typescript", "ts", "javascript", "js",
    "python", "py",
    "go", "golang",
    "java",
    "ruby", "rb",
    "jsx", "tsx",
} | set(FRAMEWORK_MAPPING.keys())

CUSTOM_FRAMEWORK_EXTENSIONS = {'vue', 'svelte', 'astro', 'jsx', 'tsx'}

# File extensions considered as documentation files
DOC_EXTENSIONS = (".md", ".mdx")

CODE_EXTENSIONS = (".ts", ".tsx", ".json", ".mts", ".cts", ".py", ".pyw", ".toml", ".java", ".go", ".mod")