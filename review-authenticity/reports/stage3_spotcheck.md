# Stage 3B - Consistency Spot Check

## Near-duplicate image pairs (pHash Hamming <= 6)

- Pair 1: distance=0, image1=09ea84e1726f1646 (reviews=1), image2=7e869b4192db4b0b (reviews=1); title1='4 great dramatic natural lash styles!'; title2='Great full lashes'
- Pair 2: distance=0, image1=385b4706347e793e (reviews=1), image2=4b60615a0971f7d6 (reviews=1); title1='Yes, yes, yes!!!!! I hope this seller stays in business 4ever! Wish I could orde'; title2='Yes, yes, yes!!!!!  I hope this seller stays in business 4ever!'
- Pair 3: distance=0, image1=41360c77b436eb95 (reviews=1), image2=f050fe14caa8a616 (reviews=1); title1='Great Addition!! Fits EVERYTHING!'; title2='UPDATED...'
- Pair 4: distance=0, image1=52004175f5d36424 (reviews=1), image2=aa63074f090b6334 (reviews=1); title1='I love n need this wig'; title2='Cute wig'
- Pair 5: distance=0, image1=62e86ec701e4f7f6 (reviews=1), image2=f05f0839e5a0de00 (reviews=1); title1='Hair Clips'; title2='Claw Clips'
- Pair 6: distance=0, image1=6ce6b7154cc6bfd3 (reviews=1), image2=64dd63f94ac106d9 (reviews=1); title1='Yes, yes, yes!!!!! I hope this seller stays in business 4ever! Wish I could orde'; title2='Yes, yes, yes!!!!!  I hope this seller stays in business 4ever!'
- Pair 7: distance=0, image1=799986ae684702dd (reviews=1), image2=eb472fbce5a6e7a3 (reviews=1); title1='Most bang for your buck'; title2='Amazing quality for the price'
- Pair 8: distance=0, image1=a875ea69a6d828fa (reviews=1), image2=b2c9af8e9e67a10c (reviews=1); title1='Great lashes at a low price!'; title2='Beautiful, luscious lashes at a great price!'
- Pair 9: distance=0, image1=aacf90c285a3a6a2 (reviews=1), image2=906b9b84df2c9fab (reviews=1); title1='4 great dramatic natural lash styles!'; title2='Great full lashes'
- Pair 10: distance=0, image1=abc3efb30e2b8bea (reviews=1), image2=2e771c4bcb90d7c5 (reviews=1); title1='Quick and great'; title2='Awesome stuff!'

## Lowest c_ti examples (CLIP text-image cosine)

- review_id=8e3414228b733d8b c_ti=0.132 rating=4.0 brand=fu shen text='Looks good fella food | Box was crappie love the hand'
- review_id=d8f27c1325ddbcf7 c_ti=0.135 rating=5.0 brand=tiboon text='Works great | So this came with a couple of clips, pony tail holders, and a heat resistant glove. Adorable bonuses.  The on switch is inside of the handle so no accidental temp changes or turning it o'
- review_id=a15be6129a0ab428 c_ti=0.139 rating=5.0 brand=honeybee gardens text='Clean ingredients and great volume | Mascara and lip liner are my favorite from this brand. Also I’ve given the bay rum aftershave as a gift and heard really good feedback. I started ordering directly'
- review_id=a85a0ae8cd110df9 c_ti=0.142 rating=4.0 brand=zwjsh text='Better then excepted | This pics are from when I first put it on without much styling. As you can see it needs to be plucked. Wasn’t sure I’d like the one 4x4 but it actually stays in my head better a'
- review_id=8e0383ae2085cba4 c_ti=0.142 rating=3.0 brand=newcally text='Empty glue bottle | Everything except glue is great the bottle of glue has nothing in it it’s just an empty bottle.'
- review_id=9c3e393918052d2a c_ti=0.151 rating=2.0 brand=zhanmai text='Not Adult Size | These arrived today and I was so excited to get them. The colors are great and they look good but are lighter weight than my original and much smaller. In the photos you can see compa'
- review_id=bd7fcdec4a30190b c_ti=0.154 rating=5.0 brand=cdbovid text='Love these little guys | This set stood out to me for the combo of colors, sizes and different shapes of the Barrettes. I have only used two so far: circle and long skinny one. I have curly fine hair '
- review_id=143fe4f777a0d54c c_ti=0.155 rating=4.0 brand=marine forest text='A Little Hard - But Great Color! | This set of lip liners are a great set of Reds - and the colors are great. The only problem for me was that they are a little hard which means sometimes they are a l'

## Manual visual review
- Contact sheet of pairs 1-5: `stage3_near_duplicate_pairs_sample.png`.
- The five inspected pairs are pixel-identical photos reused across different review titles (e.g., a selfie reused for two lash/wig reviews, the same hair photo used twice, the same makeup set posted by two reviews, the same selfie used twice, and the same hair-clip set used twice).

## Interpretation
- Low c_ti is a suspiciousness *indicator* only, not proof of a fake review.
- Low c_rs means rating and text sentiment disagree; it may reflect mixed-feeling reviews.
- c_ir is non-zero only where near-duplicate images appear across different reviews; shared stock/promotional images can cause legitimate matches.
- Missing-image reviews keep `has_image=0` and NaN consistency scores; absence is never treated as suspicious.