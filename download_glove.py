import gensim.downloader as api
wv = api.load("glove-wiki-gigaword-50")  # 66MB     # if using clusters where internet access is unavailable on compute node, you can call this line on log in node to download GloVe, and code should work fine on compute node. 
