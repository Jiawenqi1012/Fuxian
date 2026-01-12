from os import path
from tree_sitter import Language, Parser
from pathlib import Path
import glob, os
import numpy as np
import logging
import urllib.request
from urllib3.exceptions import InsecureRequestWarning
from tqdm import tqdm
import zipfile
import shutil
import platform

import ssl

ssl._create_default_https_context = ssl._create_unverified_context





class ASTParser():
    import logging
    LOGGER = logging.getLogger('ASTParser')

    def __init__(self, language='c'):
        # ------------ To initialize for the treesitter parser ------------
        home = str(Path.home())
        cd = os.getcwd()
        plat = platform.system()
        p = path.join(home, ".tree-sitter")
        os.chdir(path.join(p, "bin"))
        self.languages = {}
        #  download



        self.languages = Language(r'C:\Users\Administrator\.tree-sitter\bin\c.so', 'c')

        os.chdir(cd)
        self.parser = Parser()

        self.language = language
        if self.language is None:
            logging.info(
                "Cannot find language configuration, using java parser as the default to parse the code into AST")
            self.language = "java"

        lang = self.languages
        if lang:
            self.parser.set_language(lang)
        else:
            logging.error("Language not found: {}".format(self.language))

    # -----------------------------------------------------------------

    def parse_with_language(self, code_snippet, language):
        lang = self.languages.get(language)
        if lang:
            self.parser.set_language(lang)
            return self.parser.parse(code_snippet)
        else:
            logging.error("Language not found: {}".format(language))
            return None

    def parse(self, code_snippet):
        return self.parser.parse(code_snippet)

    def set_language(self, language):
        lang = self.languages
        if lang:
            self.parser.set_language(lang)
            return lang
        else:
            logging.error("Language not found: {}".format(language))
            return None

if __name__ == "__main__":
    ASTParser()